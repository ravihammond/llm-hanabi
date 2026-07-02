import process from 'node:process';
import {existsSync} from 'node:fs';
import {spawnSync} from 'node:child_process';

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
} from './provider.mts';
import { PREPARE_CODEX_HOME_COMMAND } from './codex-home.mts';

const DINDTEST_SUBMODULE_TIMEOUT_MS = 300_000;
const DINDTEST_VENV_PATH = '.dindtest-venv';
const DINDTEST_PIP_RETRIES = 10;
const DINDTEST_PIP_TIMEOUT_SECONDS = 300;
const DINDTEST_HANABI_LIVE_DEPENDENCIES = [
  'pyyaml',
  'websockets',
] as const;
const DINDTEST_COPY_TO_WORKTREE_ENV = 'DINDTEST_COPY_TO_WORKTREE';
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
      mounts: COMMON_SANDBOX_MOUNTS,
    });
  }

  return dockerCompose();
}

async function runDirectExec(
  sandboxProvider: SandboxProvider,
  command: string,
): Promise<void> {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const copyToWorktree = workingTreeCopyPaths();
  const sandbox = await sandcastleCreateSandbox({
    branch,
    sandbox: sandboxProvider,
    ...(copyToWorktree.length > 0 ? {copyToWorktree} : {}),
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

function workingTreeCopyPaths(): string[] {
  const override = process.env[DINDTEST_COPY_TO_WORKTREE_ENV];
  if (override !== undefined) {
    return parseCopyPaths(override);
  }

  const paths = new Set<string>();
  for (const args of [
    ['ls-files', '--modified', '--others', '--exclude-standard'],
    ['diff', '--name-only', '--cached'],
  ]) {
    const result = spawnSync('git', args, {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    if (result.status !== 0) {
      throw new Error(
        `failed to inspect working tree with git ${args.join(' ')}: ${result.stderr.trim()}`,
      );
    }
    for (const filePath of parseCopyPaths(result.stdout)) {
      paths.add(filePath);
    }
  }

  return [...paths].filter((filePath) => existsSync(filePath));
}

function parseCopyPaths(rawPaths: string): string[] {
  return rawPaths
    .split(/\r?\n/)
    .map((filePath) => filePath.trim())
    .filter(Boolean);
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

function shellSingleQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

function shellPackageSpec(value: string): string {
  return /^[A-Za-z0-9._-]+$/.test(value) ? value : shellSingleQuote(value);
}

function buildHanabiLiveCommand(configPath: string): string {
  const dependencySpecs = DINDTEST_HANABI_LIVE_DEPENDENCIES.map(shellPackageSpec);
  return [
    `python3 -m venv ${DINDTEST_VENV_PATH}`,
    `. ${DINDTEST_VENV_PATH}/bin/activate`,
    [
      'python -m pip install',
      '--disable-pip-version-check',
      `--timeout ${DINDTEST_PIP_TIMEOUT_SECONDS}`,
      `--retries ${DINDTEST_PIP_RETRIES}`,
      '--quiet',
      ...dependencySpecs,
    ].join(' '),
    [
      'PYTHONPATH=src',
      'python -m hanabi_live.cli',
      `--config ${configPath}`,
      '--no-browser',
    ].join(' '),
  ].join(' && ');
}

async function main(): Promise<void> {
  const options = parseOptions();
  const command = buildHanabiLiveCommand(options.config);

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
