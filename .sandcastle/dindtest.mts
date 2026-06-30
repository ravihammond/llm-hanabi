import {homedir} from 'node:os';
import path from 'node:path';
import process from 'node:process';
import {fileURLToPath, pathToFileURL} from 'node:url';

import {
  codex,
  createSandbox,
  run,
} from '@ai-hero/sandcastle';
import {Command, CommanderError} from '@commander-js/extra-typings';

import {
  buildProvider,
  COMMON_SANDBOX_MOUNTS,
  dockerCompose,
  DOCKER_CAPABLE_DOCKER_HOST,
  DOCKER_CAPABLE_IMAGE_NAME,
  DOCKER_CAPABLE_WORKTREE_PATH,
  DIND_SIDECAR_CONTAINER_NAME,
  sandboxEnv,
  type DockerComposeDriver,
  type NamedSandboxProvider,
} from './provider.mts';

export const DINDTEST_COMPOSE_PROJECT_NAME = 'sandcastle-llm-hanabi-dindtest';
export const DINDTEST_AGENT_SERVICE_NAME = 'agent';
export const DINDTEST_AGENT_CONTAINER_NAME =
  'sandcastle-llm-hanabi-dind-agent';
export const DINDTEST_COMPOSE_FILE = fileURLToPath(
  new URL('./docker-compose.dindtest.yml', import.meta.url),
);
export const DINDTEST_CODEX_SHARED_HOST_PATH_ENV =
  'SANDCASTLE_CODEX_SHARED_HOST_PATH';
export const DINDTEST_AGENTS_HOST_PATH_ENV =
  'SANDCASTLE_AGENTS_HOST_PATH';

interface BuildDindtestProviderOptions {
  readonly withDocker: boolean;
  readonly githubToken?: string;
  readonly dockerComposeDriver?: DockerComposeDriver;
}

export function buildDindtestProvider(
  options: BuildDindtestProviderOptions,
): NamedSandboxProvider {
  if (!options.withDocker) {
    return buildProvider({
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
      DOCKER_HOST: DOCKER_CAPABLE_DOCKER_HOST,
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
    readiness: {
      command: `docker version >/dev/null && test -d ${DOCKER_CAPABLE_WORKTREE_PATH}`,
    },
    driver: options.dockerComposeDriver,
  });

  return Object.assign(provider, {imageName: DOCKER_CAPABLE_IMAGE_NAME});
}

function parseOptions(argv: readonly string[] = process.argv) {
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
) {
  const sandbox = await createSandbox({
    branch: `sandcastle/dindtest-exec-${Date.now()}`,
    sandbox: sandboxProvider,
  });

  try {
    const result = await sandbox.exec(command);
    process.stdout.write(result.stdout);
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
      env: {CODEX_HOME: '/home/agent/.codex'},
    }),
    prompt,
    maxIterations: 1,
    branchStrategy: {type: 'head'},
    logging: {type: 'stdout', verbose: true},
  });
}

export async function main(
  argv: readonly string[] = process.argv,
): Promise<void> {
  const options = parseOptions(argv);

  const command = `uv run hanabi-live play --config ${options.config} --no-browser`;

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
