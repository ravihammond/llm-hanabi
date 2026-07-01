import {
  execFile as nodeExecFile,
  execFileSync as nodeExecFileSync,
} from 'node:child_process';
import { copyFile, mkdir } from 'node:fs/promises';
import { homedir } from 'node:os';
import path from 'node:path';
import process from 'node:process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { promisify } from 'node:util';

import {
  codex,
  createSandbox as sandcastleCreateSandbox,
  run as sandcastleRun,
  type CloseResult,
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
import {PREPARE_CODEX_HOME_COMMAND} from './codex-home.mts';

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
export const DINDTEST_COPY_TO_WORKTREE_PATHS = [
  'docker-compose.hanabi-live.yml',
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

interface MainDeps {
  readonly buildProvider?: (
    options: BuildDindtestProviderOptions,
  ) => NamedSandboxProvider;
  readonly createSandbox?: typeof sandcastleCreateSandbox;
  readonly registerWorktreeExitCleanup?: (
    worktreePath: string,
    branch: string,
  ) => () => void;
  readonly removeWorktree?: (
    worktreePath: string,
    branch: string,
  ) => Promise<void>;
  readonly stageConfigFile?: (
    configFile: ResolvedConfigFile,
    worktreePath: string,
  ) => Promise<void>;
  readonly run?: typeof sandcastleRun;
  readonly cwd?: string;
  readonly env?: NodeJS.ProcessEnv;
  readonly stdout?: Pick<NodeJS.WriteStream, 'write'>;
  readonly stderr?: Pick<NodeJS.WriteStream, 'write'>;
}

const execFile = promisify(nodeExecFile);

interface ResolvedConfigFile {
  readonly sourcePath: string;
  readonly worktreeRelativePath: string;
  readonly sandboxPath: string;
}

function resolveConfigFile(configPath: string, cwd: string): ResolvedConfigFile {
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
  return {
    sourcePath,
    worktreeRelativePath,
    sandboxPath: worktreeRelativePath.split(path.sep).join(path.posix.sep),
  };
}

async function stageConfigFile(
  configFile: ResolvedConfigFile,
  worktreePath: string,
): Promise<void> {
  const targetPath = path.join(worktreePath, configFile.worktreeRelativePath);
  await mkdir(path.dirname(targetPath), { recursive: true });
  await copyFile(configFile.sourcePath, targetPath);
}

function shellQuote(value: string): string {
  if (/^[A-Za-z0-9_./:=+-]+$/.test(value)) {
    return value;
  }
  return `'${value.replaceAll("'", "'\\''")}'`;
}

function isDindtestExecBranch(branch: string): boolean {
  return branch.startsWith('sandcastle/dindtest-exec-');
}

export async function forceRemoveWorktree(
  worktreePath: string,
  branch: string,
): Promise<void> {
  await execFile('git', ['worktree', 'remove', '--force', worktreePath], {
    cwd: process.cwd(),
  });
  if (!isDindtestExecBranch(branch)) {
    return;
  }
  await execFile('git', ['branch', '-D', branch], {
    cwd: process.cwd(),
  }).catch(() => undefined);
}

function forceRemoveWorktreeSync(worktreePath: string, branch: string): void {
  nodeExecFileSync('git', ['worktree', 'remove', '--force', worktreePath], {
    cwd: process.cwd(),
    stdio: 'ignore',
  });
  if (!isDindtestExecBranch(branch)) {
    return;
  }
  try {
    nodeExecFileSync('git', ['branch', '-D', branch], {
      cwd: process.cwd(),
      stdio: 'ignore',
    });
  } catch {
    // The worktree is the important cleanup; branch deletion is best-effort.
  }
}

function registerWorktreeExitCleanup(
  worktreePath: string,
  branch: string,
): () => void {
  const cleanup = () => {
    try {
      forceRemoveWorktreeSync(worktreePath, branch);
    } catch {
      // Process exit cleanup is best-effort only.
    }
  };
  process.once('exit', cleanup);
  return () => {
    process.removeListener('exit', cleanup);
  };
}

async function removePreservedWorktree(
  closeResult: CloseResult | undefined,
  branch: string,
  removeWorktree: (worktreePath: string, branch: string) => Promise<void>,
): Promise<void> {
  if (closeResult?.preservedWorktreePath === undefined) {
    return;
  }
  await removeWorktree(closeResult.preservedWorktreePath, branch);
}

export function buildSubmoduleWorktreeHooks() {
  return {
    host: {
      onWorktreeReady: [
        {
          command: DINDTEST_PREPARE_SUBMODULES_COMMAND,
          timeoutMs: DINDTEST_SUBMODULE_TIMEOUT_MS,
        },
      ],
    },
  };
}

function buildAgentPromptHooks() {
  return {
    ...buildSubmoduleWorktreeHooks(),
    sandbox: {
      onSandboxReady: [{ command: PREPARE_CODEX_HOME_COMMAND }],
    },
  };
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

export function parseOptions(argv: readonly string[] = process.argv) {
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
    .parse([...argv]);

  return command.opts();
}

async function runDirectExec(
  sandboxProvider: NamedSandboxProvider,
  command: string,
  configFile: ResolvedConfigFile,
  deps: Required<
    Pick<
      MainDeps,
      | 'createSandbox'
      | 'registerWorktreeExitCleanup'
      | 'removeWorktree'
      | 'stageConfigFile'
      | 'stdout'
      | 'stderr'
    >
  >,
) {
  const branch = `sandcastle/dindtest-exec-${Date.now()}`;
  const sandbox = await deps.createSandbox({
    branch,
    sandbox: sandboxProvider,
    copyToWorktree: [...DINDTEST_COPY_TO_WORKTREE_PATHS],
    hooks: buildSubmoduleWorktreeHooks(),
  });
  const unregisterWorktreeExitCleanup = deps.registerWorktreeExitCleanup(
    sandbox.worktreePath,
    branch,
  );

  try {
    await deps.stageConfigFile(configFile, sandbox.worktreePath);
    let streamedStdout = false;
    const result = await sandbox.exec(command, {
      onLine: (line) => {
        streamedStdout = true;
        deps.stdout.write(`${line}\n`);
      },
    });
    if (!streamedStdout) {
      deps.stdout.write(result.stdout);
    }
    deps.stderr.write(result.stderr);
    if (result.exitCode !== 0) {
      throw new Error(`sandbox.exec failed with exit code ${result.exitCode}`);
    }
  } finally {
    try {
      await removePreservedWorktree(
        await sandbox.close(),
        branch,
        deps.removeWorktree,
      );
    } finally {
      unregisterWorktreeExitCleanup();
    }
  }
}

async function runViaAgentPrompt(
  sandboxProvider: NamedSandboxProvider,
  command: string,
  run: typeof sandcastleRun,
) {
  const completionSignal = 'DINDTEST_COMPLETE';
  const prompt = `
  Run this command: \`${command}\`.
  When finished, print exactly: ${completionSignal}
  `;

  await run({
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
    hooks: buildAgentPromptHooks(),
  });
}

export async function main(
  argv: readonly string[] = process.argv,
  deps: MainDeps = {},
): Promise<void> {
  const options = parseOptions(argv);
  const cwd = deps.cwd ?? process.cwd();
  const env = deps.env ?? process.env;
  const configFile = resolveConfigFile(options.config, cwd);
  const command = `uv run --no-cache hanabi-live --config ${shellQuote(configFile.sandboxPath)} --no-browser`;

  const provider = (deps.buildProvider ?? buildDindtestProvider)({
    withDocker: options.docker,
    githubToken: env.GH_TOKEN,
  });

  if (options.exec) {
    await runDirectExec(
      provider,
      command,
      configFile,
      {
        createSandbox: deps.createSandbox ?? sandcastleCreateSandbox,
        registerWorktreeExitCleanup:
          deps.registerWorktreeExitCleanup ?? registerWorktreeExitCleanup,
        removeWorktree: deps.removeWorktree ?? forceRemoveWorktree,
        stageConfigFile: deps.stageConfigFile ?? stageConfigFile,
        stdout: deps.stdout ?? process.stdout,
        stderr: deps.stderr ?? process.stderr,
      },
    );
    return;
  }

  await runViaAgentPrompt(
    provider,
    command,
    deps.run ?? sandcastleRun,
  );
}

if (
  process.argv[1] !== undefined &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  try {
    await main();
  } catch (error) {
    if (error instanceof CommanderError) {
      process.exit(error.exitCode);
    }
    throw error;
  }
}
