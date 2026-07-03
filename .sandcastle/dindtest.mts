import process from 'node:process';

import {
  codex,
  createSandbox,
  run,
} from '@ai-hero/sandcastle';
import { Command, CommanderError } from '@commander-js/extra-typings';

import { dockerCompose } from './docker-compose.ts';

const PREPARE_SUBMODULES_COMMAND = "GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive";
const SUBMODULE_TIMEOUT_MS = 300_000;

function createDindtestSandbox() {
  return dockerCompose({
    composeFile: '.sandcastle/compose.yaml',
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
    worktreeMountServices: ['docker'],
  });
}

async function runDirectExec(command: string): Promise<void> {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const sandbox = await createSandbox({
    branch,
    sandbox: createDindtestSandbox(),
    hooks: {
      host: {
        onWorktreeReady: [
          {
            command: PREPARE_SUBMODULES_COMMAND,
            timeoutMs: SUBMODULE_TIMEOUT_MS,
          },
        ],
      },
    },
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
  When the game is ready, print the join link, and I'll play
  When finished, print exactly: ${completionSignal}.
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
    logging: { type: 'stdout', verbose: true },
    hooks: {
      host: {
        onWorktreeReady: [
          {
            command: PREPARE_SUBMODULES_COMMAND,
            timeoutMs: SUBMODULE_TIMEOUT_MS,
          },
        ],
      },
    },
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
