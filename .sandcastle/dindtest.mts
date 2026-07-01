import process from 'node:process';
import { fileURLToPath } from 'node:url';

import {
  codex,
  createSandbox as sandcastleCreateSandbox,
  run as sandcastleRun,
  type SandboxProvider,
} from '@ai-hero/sandcastle';
import { docker } from '@ai-hero/sandcastle/sandboxes/docker';
import { Command, CommanderError } from '@commander-js/extra-typings';

import {
  COMMON_SANDBOX_MOUNTS,
  dockerCompose,
  sandboxEnv,
} from './provider.mts';
import { PREPARE_CODEX_HOME_COMMAND } from './codex-home.mts';

const DINDTEST_COMPOSE_FILE = fileURLToPath(
  new URL('./docker-compose.dindtest.yml', import.meta.url),
);
const DINDTEST_SUBMODULE_TIMEOUT_MS = 300_000;
const DINDTEST_SUBMODULE_PATHS = [
  'third_party/hanabi-live',
  'third_party/willflame-bot',
] as const;
const DINDTEST_PREPARE_SUBMODULES_COMMAND = [
  `GIT_TERMINAL_PROMPT=0 git submodule sync --recursive -- ${DINDTEST_SUBMODULE_PATHS.join(' ')}`,
  `GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive -- ${DINDTEST_SUBMODULE_PATHS.join(' ')}`,
  'test -f third_party/hanabi-live/install/database_schema.sql',
  'test -f third_party/willflame-bot/package.json',
].join(' && ');

function buildProvider(withDocker: boolean): SandboxProvider {
  if (!withDocker) {
    return docker({
      env: sandboxEnv(process.env.GH_TOKEN),
      mounts: COMMON_SANDBOX_MOUNTS,
    });
  }

  return dockerCompose({
    composeFile: DINDTEST_COMPOSE_FILE,
    env: sandboxEnv(process.env.GH_TOKEN),
  });
}

async function runDirectExec(
  sandboxProvider: SandboxProvider,
  command: string,
): Promise<void> {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const sandbox = await sandcastleCreateSandbox({
    branch,
    sandbox: sandboxProvider,
    hooks: {
      host: {
        onWorktreeReady: [
          {
            command: DINDTEST_PREPARE_SUBMODULES_COMMAND,
            timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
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

async function runViaAgentPrompt(
  sandboxProvider: SandboxProvider,
  command: string,
): Promise<void> {
  const completionSignal = 'DINDTEST_COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When the game is ready, print the join link, and I'll play
  When finished, print exactly: ${completionSignal}.
  `;

  await sandcastleRun({
    name: 'hanabi-live',
    sandbox: sandboxProvider,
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
            command: DINDTEST_PREPARE_SUBMODULES_COMMAND,
            timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
          },
        ],
      },
      sandbox: {
        onSandboxReady: [{ command: PREPARE_CODEX_HOME_COMMAND }],
      },
    },
  });
}

function parseOptions() {
  const command = new Command()
    .name('dindtest')
    .requiredOption(
      '--config <path-to-yaml>',
      '--config is required; requires a value.',
    )
    .option('--docker', 'Run inside the Docker-capable Sandcastle Sandbox.', false)
    .option(
      '--exec',
      'Run the Hanabi live command directly via sandbox.exec().',
      false,
    )
    .allowExcessArguments(false)
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });
  return command.opts();
}

async function main(): Promise<void> {
  const options = parseOptions();
  const command = `uv run --no-cache hanabi-live --config ${options.config} --no-browser`;

  const provider = buildProvider(options.docker);

  if (options.exec) {
    await runDirectExec(provider, command);
    return;
  }

  await runViaAgentPrompt(provider, command);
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
