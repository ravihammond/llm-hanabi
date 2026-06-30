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
const SHELL_DOCKER_HOST_EXPANSION = '${DOCKER_HOST:-}';
export const DINDTEST_DOCKER_SMOKE_COMMAND = String.raw`
set -eu

test "$(pwd)" = "${DOCKER_CAPABLE_WORKTREE_PATH}"
test "${SHELL_DOCKER_HOST_EXPANSION}" = "tcp://127.0.0.1:2375"
docker version
test -z "$(git status --short)"

smoke_dir=/tmp/sandcastle-docker-smoke
compose_file="$smoke_dir/compose.yml"
rm -rf "$smoke_dir"
mkdir -p "$smoke_dir"
cleanup() {
  docker compose -f "$compose_file" down >/dev/null 2>&1 || true
  rm -rf "$smoke_dir"
}
trap cleanup EXIT
wait_for() {
  attempts="$1"
  shift
  while [ "$attempts" -gt 1 ]; do
    if "$@"; then
      return 0
    fi
    attempts=$((attempts - 1))
    sleep 1
  done
  "$@"
}
compose_logs_include_ready() {
  docker compose -f "$compose_file" logs | grep -F 'sandcastle nested compose log ready'
}
curl_localhost_smoke() {
  test "$(curl -fsS http://localhost:18080)" = "sandcastle nested compose ok"
}

docker run --rm --mount type=bind,source=${DOCKER_CAPABLE_WORKTREE_PATH},target=/workspace,readonly busybox:1.36 sh -c 'test -e /workspace/.git'
cat > "$compose_file" <<'YAML'
services:
  web:
    image: busybox:1.36
    command: sh -c "test -e /workspace/.git && mkdir -p /www && printf 'sandcastle nested compose log ready\n' && printf 'sandcastle nested compose ok\n' > /www/index.html && httpd -f -p 8080 -h /www"
    volumes:
      - type: bind
        source: /home/agent/workspace
        target: /workspace
        read_only: true
    ports:
      - "127.0.0.1:18080:8080"
YAML

docker compose -f "$compose_file" up -d
wait_for 10 compose_logs_include_ready
wait_for 10 curl_localhost_smoke
docker compose -f "$compose_file" down
trap - EXIT
rm -rf "$smoke_dir"

test -z "$(git status --short)"
printf '%s\n' 'DINDTEST_SMOKE_COMPLETE'
`.trim();

interface BuildDindtestProviderOptions {
  readonly withDocker: boolean;
  readonly githubToken?: string;
  readonly dockerComposeDriver?: DockerComposeDriver;
}

interface DindtestCliOptions {
  readonly config?: string;
  readonly docker: boolean;
  readonly exec: boolean;
  readonly smoke: boolean;
}

interface DindtestRuntime {
  readonly buildProvider?: typeof buildDindtestProvider;
  readonly createSandbox?: typeof createSandbox;
  readonly run?: typeof run;
  readonly env?: NodeJS.ProcessEnv;
  readonly stdout?: Pick<NodeJS.WriteStream, 'write'>;
  readonly stderr?: Pick<NodeJS.WriteStream, 'write'>;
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

export function parseOptions(
  argv: readonly string[] = process.argv,
): DindtestCliOptions {
  const command = new Command()
    .name('dindtest')
    .option(
      '--config <path-to-yaml>',
      '--config is required unless --smoke is set; requires a value.',
    )
    .option('--docker', 'Run inside the Docker-capable Sandcastle Sandbox.', false)
    .option(
      '--smoke',
      'Run the Docker-capable dindtest smoke script instead of Hanabi live.',
      false,
    )
    .option(
      '--exec',
      'Run the selected dindtest command directly via sandbox.exec().',
      false,
    )
    .allowExcessArguments(false)
    .exitOverride()
    .parse([...argv]);

  const options = command.opts();
  if (options.smoke && !options.docker) {
    command.error('error: --smoke requires --docker');
  }
  if (!options.smoke && options.config === undefined) {
    command.error(
      'error: --config is required unless --smoke is set; requires a value.',
    );
  }

  return options;
}

async function runDirectExec(
  sandboxProvider: NamedSandboxProvider,
  command: string,
  runtime: DindtestRuntime = {},
) {
  const createSandboxFn = runtime.createSandbox ?? createSandbox;
  const stdout = runtime.stdout ?? process.stdout;
  const stderr = runtime.stderr ?? process.stderr;
  const sandbox = await createSandboxFn({
    branch: `sandcastle/dindtest-exec-${Date.now()}`,
    sandbox: sandboxProvider,
  });

  try {
    const result = await sandbox.exec(command);
    stdout.write(result.stdout);
    stderr.write(result.stderr);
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
  runtime: DindtestRuntime = {},
) {
  const completionSignal = 'DINDTEST_COMPLETE';
  const prompt = `
  Run this shell command exactly:
  \`\`\`sh
  ${command}
  \`\`\`
  When finished, print exactly: ${completionSignal}
  `;

  const runFn = runtime.run ?? run;
  await runFn({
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
  runtime: DindtestRuntime = {},
): Promise<void> {
  const options = parseOptions(argv);

  const command = options.smoke
    ? DINDTEST_DOCKER_SMOKE_COMMAND
    : `uv run hanabi-live play --config ${options.config} --no-browser`;
  const buildProviderFn = runtime.buildProvider ?? buildDindtestProvider;
  const env = runtime.env ?? process.env;

  const provider = buildProviderFn({
    withDocker: options.docker,
    githubToken: env.GH_TOKEN,
  });

  if (options.exec) {
    await runDirectExec(provider, command, runtime);
    return;
  }

  await runViaAgentPrompt(provider, command, runtime);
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
