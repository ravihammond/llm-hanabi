import { homedir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';

import {
  codex,
  createSandbox as sandcastleCreateSandbox,
  run as sandcastleRun,
} from '@ai-hero/sandcastle';
import { Command, CommanderError } from '@commander-js/extra-typings';

import {
  buildProvider as buildStandardProvider,
  COMMON_SANDBOX_MOUNTS,
  dockerCompose,
  DOCKER_CAPABLE_IMAGE_NAME,
  DOCKER_CAPABLE_WORKTREE_PATH,
  DIND_SIDECAR_CONTAINER_NAME,
  sandboxEnv,
  type DockerComposeDriver,
  type NamedSandboxProvider,
} from './provider.mts';
import { PREPARE_CODEX_HOME_COMMAND } from './codex-home.mts';

export const DINDTEST_COMPOSE_PROJECT_NAME = 'sandcastle-llm-hanabi-dindtest';
export const DINDTEST_AGENT_SERVICE_NAME = 'agent';
export const DINDTEST_AGENT_CONTAINER_NAME =
  'sandcastle-llm-hanabi-dind-agent';
export const DINDTEST_DIND_IMAGE_NAME = 'docker:dind';
export const DINDTEST_COMPOSE_FILE = fileURLToPath(
  new URL('./docker-compose.dindtest.yml', import.meta.url),
);
export const DINDTEST_CODEX_SHARED_HOST_PATH_ENV =
  'SANDCASTLE_CODEX_SHARED_HOST_PATH';
export const DINDTEST_AGENTS_HOST_PATH_ENV =
  'SANDCASTLE_AGENTS_HOST_PATH';
export const DINDTEST_SUBMODULE_TIMEOUT_MS = 300_000;
export const DINDTEST_SUBMODULE_PATHS = [
  'third_party/hanabi-live',
  'third_party/willflame-bot',
] as const;
export const DINDTEST_PREPARE_SUBMODULES_COMMAND = [
  `GIT_TERMINAL_PROMPT=0 git submodule sync --recursive -- ${DINDTEST_SUBMODULE_PATHS.join(' ')}`,
  `GIT_TERMINAL_PROMPT=0 git submodule update --init --recursive -- ${DINDTEST_SUBMODULE_PATHS.join(' ')}`,
  'test -f third_party/hanabi-live/install/database_schema.sql',
  'test -f third_party/willflame-bot/package.json',
].join(' && ');

interface BuildDindtestProviderOptions {
  readonly withDocker: boolean;
  readonly githubToken?: string;
  readonly dockerComposeDriver?: DockerComposeDriver;
}

export interface DindtestOptions {
  readonly config: string;
  readonly docker: boolean;
  readonly exec: boolean;
}

export function resolveConfigPath(configPath: string, cwd: string): string {
  const sourcePath = path.resolve(cwd, configPath);
  const worktreeRelativePath = path.relative(cwd, sourcePath);
  if (
    worktreeRelativePath === '' ||
    worktreeRelativePath.startsWith('..') ||
    path.isAbsolute(worktreeRelativePath)
  ) {
    throw new Error(
      `--config must point inside the repository worktree: ${configPath}`,
    );
  }
  return worktreeRelativePath.split(path.sep).join(path.posix.sep);
}

function shellQuote(value: string): string {
  if (/^[A-Za-z0-9_./:=+-]+$/.test(value)) {
    return value;
  }
  return `'${value.replaceAll("'", "'\\''")}'`;
}

export function buildHanabiLiveCommand(configPath: string): string {
  return `uv run --no-cache hanabi-live --config ${shellQuote(configPath)} --no-browser`;
}

export function buildDindtestProvider(
  options: BuildDindtestProviderOptions,
): NamedSandboxProvider {
  if (!options.withDocker) {
    return buildStandardProvider({
      withDocker: false,
      githubToken: options.githubToken,
    });
  }

  const provider = dockerCompose({
    composeFile: DINDTEST_COMPOSE_FILE,
    projectName: DINDTEST_COMPOSE_PROJECT_NAME,
    serviceName: DINDTEST_AGENT_SERVICE_NAME,
    env: {
      ...sandboxEnv(options.githubToken),
      [DINDTEST_CODEX_SHARED_HOST_PATH_ENV]: path.join(
        homedir(),
        '.codex-shared',
      ),
      [DINDTEST_AGENTS_HOST_PATH_ENV]: path.join(homedir(), '.agents'),
    },
    mounts: COMMON_SANDBOX_MOUNTS,
    replaceContainers: [
      DINDTEST_AGENT_CONTAINER_NAME,
      DIND_SIDECAR_CONTAINER_NAME,
    ],
    publicPullImages: [DINDTEST_DIND_IMAGE_NAME],
    readiness: {
      command: `docker version >/dev/null && test -d ${DOCKER_CAPABLE_WORKTREE_PATH}`,
    },
    driver: options.dockerComposeDriver,
  });

  return Object.assign(provider, { imageName: DOCKER_CAPABLE_IMAGE_NAME });
}

function createDindtestCommand() {
  return new Command()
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
    .exitOverride();
}

export function parseDindtestArgs(args: readonly string[]): DindtestOptions {
  const command = createDindtestCommand().parse([...args], { from: 'user' });
  const options = command.opts();
  return {
    config: options.config,
    docker: options.docker,
    exec: options.exec,
  };
}

function parseOptions(): DindtestOptions {
  const command = createDindtestCommand().parse();
  const options = command.opts();

  return {
    config: options.config,
    docker: options.docker,
    exec: options.exec,
  };
}

async function runDirectExec(
  sandboxProvider: NamedSandboxProvider,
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
  sandboxProvider: NamedSandboxProvider,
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

async function main(): Promise<void> {
  const options = parseOptions();
  const cwd = process.cwd();
  const configPath = resolveConfigPath(options.config, cwd);
  const command = buildHanabiLiveCommand(configPath);

  const provider = buildDindtestProvider({
    withDocker: options.docker,
    githubToken: process.env.GH_TOKEN,
  });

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
