import {execFileSync} from 'node:child_process';
import {mkdirSync} from 'node:fs';

import {
  createBindMountSandboxProvider,
  type BindMountCreateOptions,
  type BindMountSandboxHandle,
  type SandboxProvider,
} from '@ai-hero/sandcastle';
import {docker, type DockerOptions} from '@ai-hero/sandcastle/sandboxes/docker';

/** Standard Sandcastle agent image used by default. */
export const STANDARD_IMAGE_NAME = 'sandcastle:llm-hanabi';

/** Docker-capable Sandcastle agent image with Docker client tooling. */
export const DOCKER_CAPABLE_IMAGE_NAME = 'sandcastle:llm-hanabi-docker';

/** Loopback-only nested Docker daemon endpoint inside Docker-capable mode. */
export const DOCKER_CAPABLE_DOCKER_HOST = 'tcp://127.0.0.1:2375';

/** Repo path that both the agent and nested Docker daemon must observe. */
export const DOCKER_CAPABLE_WORKTREE_PATH = '/home/agent/workspace';

/** Image-owned project environment used instead of a bind-mounted host .venv. */
export const SANDCASTLE_UV_PROJECT_ENVIRONMENT =
  '/home/agent/.cache/llm-hanabi/venv';

/** Image-owned uv cache shared by Sandcastle setup hooks and agent commands. */
export const SANDCASTLE_UV_CACHE_DIR = '/home/agent/.cache/uv';

/** Deterministic DinD sidecar name for one Docker-capable Sandcastle run. */
export const DIND_SIDECAR_CONTAINER_NAME = 'sandcastle-llm-hanabi-dind';

/** Repo-scoped nested Docker cache volume mounted into the DinD sidecar. */
export const DIND_CACHE_VOLUME_NAME = 'sandcastle-llm-hanabi-dind-cache';

/** Empty Docker config used only when pulling the public DinD sidecar image. */
const PUBLIC_DOCKER_CONFIG_DIR = '/tmp/sandcastle-public-docker-config';

/** Sandcastle execution capability selected by the CLI. */
export type SandboxMode = 'standard' | 'docker-capable';

/** Sandbox provider plus observable image metadata used by tests/preflight. */
export type NamedSandboxProvider = SandboxProvider & {
  readonly imageName: string;
};

/** Runtime shape of a bind-mount provider; Sandcastle exports the type erased. */
type InternalBindMountProvider = SandboxProvider & {
  readonly tag: 'bind-mount';
  readonly env: Record<string, string>;
  readonly sandboxHomedir?: string;
  create(options: BindMountCreateOptions): Promise<BindMountSandboxHandle>;
};

/** Minimal host command runner shape used by the Docker-sidecar lifecycle. */
export type HostCommandRunner = (
  command: string,
  args: string[],
  options: Record<string, unknown>,
) => unknown;

/** Additional Docker provider mounts shared by both Sandcastle modes. */
export const COMMON_SANDBOX_MOUNTS: NonNullable<DockerOptions['mounts']> = [
  {
    // Mount the host's shared Codex auth/config read-only. The onSandboxReady
    // hook copies it into the agent's writable Codex home.
    hostPath: '~/.codex-shared',
    sandboxPath: '/home/agent/.codex-host',
    readonly: true,
  },
  {
    // Mount user-managed skills at $HOME/.agents/skills, which Codex scans
    // automatically for user-scoped skills.
    hostPath: '~/.agents',
    sandboxPath: '/home/agent/.agents',
    readonly: true,
  },
];

/** Environment shared by standard and Docker-capable Sandcastle sandboxes. */
export const COMMON_SANDBOX_ENV = {
  UV_PROJECT_ENVIRONMENT: SANDCASTLE_UV_PROJECT_ENVIRONMENT,
  UV_CACHE_DIR: SANDCASTLE_UV_CACHE_DIR,
};

type DockerProviderFactory = (
  options: DockerOptions,
) => InternalBindMountProvider;

interface BuildProviderOptions {
  /** Select the Docker-capable sandbox when true, otherwise standard Docker. */
  readonly withDocker: boolean;
  /** Optional GitHub token exposed to the agent as `GH_TOKEN`. */
  readonly githubToken?: string;
  /** Host command runner used by Docker-capable sidecar setup. */
  readonly exec?: HostCommandRunner;
  /** Injectable Docker provider factory for tests. */
  readonly dockerProviderFactory?: DockerProviderFactory;
}

/**
 * Builds the sandbox provider shared by Sandcastle entrypoints.
 *
 * @param options Provider mode plus optional host dependencies.
 */
export function buildProvider(
  options: BuildProviderOptions,
): NamedSandboxProvider {
  if (options.withDocker) {
    return buildDockerCapableSandbox(
      options.githubToken,
      options.exec,
      options.dockerProviderFactory,
    );
  }

  return buildStandardSandbox(options.githubToken);
}

export function sandboxEnv(
  githubToken: string | undefined,
): Record<string, string> {
  const env = {...COMMON_SANDBOX_ENV};
  if (githubToken !== undefined) {
    return {...env, GH_TOKEN: githubToken};
  }
  return env;
}

function withImageName<T extends SandboxProvider>(
  provider: T,
  imageName: string,
): T & {readonly imageName: string} {
  return Object.assign(provider, {imageName});
}

function buildStandardSandbox(
  githubToken: string | undefined,
): NamedSandboxProvider {
  return withImageName(
    docker({
      imageName: STANDARD_IMAGE_NAME,
      env: sandboxEnv(githubToken),
      mounts: COMMON_SANDBOX_MOUNTS,
    }),
    STANDARD_IMAGE_NAME,
  );
}

export function buildDockerCapableSandbox(
  githubToken: string | undefined,
  exec: HostCommandRunner = execFileSync as HostCommandRunner,
  dockerProviderFactory: DockerProviderFactory = (options) =>
    docker(options) as InternalBindMountProvider,
): NamedSandboxProvider {
  const inner = dockerProviderFactory({
    imageName: DOCKER_CAPABLE_IMAGE_NAME,
    env: {
      ...sandboxEnv(githubToken),
      DOCKER_HOST: DOCKER_CAPABLE_DOCKER_HOST,
    },
    mounts: COMMON_SANDBOX_MOUNTS,
    network: `container:${DIND_SIDECAR_CONTAINER_NAME}`,
  });

  const provider = createBindMountSandboxProvider({
    name: 'docker-capable',
    env: inner.env,
    sandboxHomedir: inner.sandboxHomedir,
    create: async (createOptions) => {
      verifyAgentWorktreeMountPath(createOptions);
      startDindSidecar(createOptions.worktreePath, exec);
      let handle: BindMountSandboxHandle;
      try {
        handle = await inner.create(createOptions);
      } catch (error) {
        stopDindSidecar(exec);
        throw error;
      }

      if (handle.worktreePath !== DOCKER_CAPABLE_WORKTREE_PATH) {
        let cleanupFailure: unknown;
        try {
          await handle.close();
        } catch (error) {
          cleanupFailure = error;
        }

        try {
          stopDindSidecar(exec);
        } catch (error) {
          cleanupFailure ??= error;
        }

        const details = cleanupFailure
          ? ` Cleanup also failed:\n${commandFailureText(cleanupFailure)}`
          : '';
        throw new Error(
          `Docker-capable Sandcastle requires the agent worktree at ${DOCKER_CAPABLE_WORKTREE_PATH}, but the provider reported ${handle.worktreePath}.${details}`,
        );
      }

      return {
        ...handle,
        close: async () => {
          let failure: unknown;
          try {
            await handle.close();
          } catch (error) {
            failure = error;
          }

          try {
            stopDindSidecar(exec);
          } catch (error) {
            failure ??= error;
          }

          if (failure) {
            throw failure;
          }
        },
      };
    },
  });

  return withImageName(provider, DOCKER_CAPABLE_IMAGE_NAME);
}

/** Safely clears Docker-capable Sandcastle state without touching host Docker. */
export function resetDockerCapableSandcastle(
  exec: HostCommandRunner = execFileSync as HostCommandRunner,
): void {
  const sidecar = inspectDindSidecar(exec);
  if (sidecar?.state === 'running') {
    throw new Error(
      `Cannot reset Docker-capable Sandcastle while sidecar ${DIND_SIDECAR_CONTAINER_NAME} is running.`,
    );
  }
  const cacheVolumeExists = dindCacheVolumeExists(exec);
  if (sidecar) {
    assertStoppedDindSidecar(sidecar);
    exec('docker', ['rm', DIND_SIDECAR_CONTAINER_NAME], {stdio: 'inherit'});
  }
  if (cacheVolumeExists) {
    exec('docker', ['volume', 'rm', DIND_CACHE_VOLUME_NAME], {stdio: 'inherit'});
  }
}

/**
 * Starts the ephemeral Docker-in-Docker sidecar for Docker-capable Sandcastle.
 *
 * The nested Docker API is bound only to loopback inside the sidecar network
 * namespace. The agent later joins that namespace with
 * `--network container:<sidecar>`, so no Docker API host port is published.
 */
export function startDindSidecar(
  worktreePath: string,
  exec: HostCommandRunner = execFileSync as HostCommandRunner,
): void {
  const sidecar = inspectDindSidecar(exec);

  if (sidecar) {
    if (sidecar.state === 'running') {
      throw new Error(
        `Docker-capable Sandcastle sidecar ${DIND_SIDECAR_CONTAINER_NAME} is already running.`,
      );
    }

    assertStoppedDindSidecar(sidecar);
    exec('docker', ['rm', DIND_SIDECAR_CONTAINER_NAME], {stdio: 'inherit'});
  }

  exec(
    'docker',
    [
      'run',
      '-d',
      '--privileged',
      '--name',
      DIND_SIDECAR_CONTAINER_NAME,
      '--mount',
      `type=volume,source=${DIND_CACHE_VOLUME_NAME},target=/var/lib/docker`,
      '--mount',
      `type=bind,source=${worktreePath},target=${DOCKER_CAPABLE_WORKTREE_PATH}`,
      'docker:dind',
      'dockerd',
      `--host=${DOCKER_CAPABLE_DOCKER_HOST}`,
      '--tls=false',
    ],
    publicDockerCliOptions({stdio: 'inherit'}),
  );

  try {
    waitForDindSidecar(exec);
    verifyDindSidecarWorktreePath(exec);
  } catch (error) {
    stopDindSidecar(exec);
    throw error;
  }
}

/** Removes the Docker-capable Sandcastle sidecar container if it exists. */
export function stopDindSidecar(
  exec: HostCommandRunner = execFileSync as HostCommandRunner,
): void {
  exec('docker', ['rm', '-f', DIND_SIDECAR_CONTAINER_NAME], {stdio: 'inherit'});
}

/**
 * Converts an unknown child-process failure into text useful for diagnosis.
 *
 * @return stderr/stdout/message text, with empty parts removed.
 */
export function commandFailureText(error: unknown): string {
  if (typeof error !== 'object' || error === null) {
    return String(error);
  }

  const failure = error as {
    message?: unknown;
    stderr?: unknown;
    stdout?: unknown;
  };
  return [failure.stderr, failure.stdout, failure.message]
    .map((value) => {
      if (Buffer.isBuffer(value)) {
        return value.toString('utf8');
      }
      return typeof value === 'string' ? value : '';
    })
    .map((value) => value.trim())
    .filter(Boolean)
    .join('\n');
}

/** Observable Docker state for the deterministic DinD sidecar, when present. */
interface DindSidecarStatus {
  /** Container state as reported by `docker ps --format {{.State}}`. */
  readonly state: string;
}

function inspectDindSidecar(
  exec: HostCommandRunner,
): DindSidecarStatus | undefined {
  const existing = commandOutput(exec, 'docker', [
    'ps',
    '-a',
    '--filter',
    `name=^${DIND_SIDECAR_CONTAINER_NAME}$`,
    '--format',
    '{{.Names}}\t{{.State}}',
  ]).trim();

  for (const line of existing.split(/\r?\n/)) {
    if (!line) {
      continue;
    }
    const [name, state] = line.split('\t');
    if (name === DIND_SIDECAR_CONTAINER_NAME && state) {
      return {state: state.toLowerCase()};
    }
  }
  return undefined;
}

function assertStoppedDindSidecar(sidecar: DindSidecarStatus): void {
  if (sidecar.state !== 'exited' && sidecar.state !== 'stopped') {
    throw new Error(
      `Refusing to remove Docker-capable Sandcastle sidecar ${DIND_SIDECAR_CONTAINER_NAME} in state ${sidecar.state}. Only a stopped or exited deterministic sidecar may be removed automatically.`,
    );
  }
}

function dindCacheVolumeExists(exec: HostCommandRunner): boolean {
  const existing = commandOutput(exec, 'docker', [
    'volume',
    'ls',
    '--format',
    '{{.Name}}',
  ]).trim();
  return existing
    .split(/\r?\n/)
    .some((name) => name === DIND_CACHE_VOLUME_NAME);
}

function commandOutput(
  exec: HostCommandRunner,
  command: string,
  args: string[],
  options: Record<string, unknown> = {stdio: ['ignore', 'pipe', 'pipe']},
): string {
  const result = exec(command, args, options);
  return Buffer.isBuffer(result) ? result.toString('utf8') : String(result ?? '');
}

function publicDockerCliOptions(
  options: Record<string, unknown>,
): Record<string, unknown> {
  mkdirSync(PUBLIC_DOCKER_CONFIG_DIR, {recursive: true});
  return {
    ...options,
    env: {
      ...process.env,
      DOCKER_CONFIG: PUBLIC_DOCKER_CONFIG_DIR,
    },
  };
}

function sleepSync(milliseconds: number): void {
  const buffer = new SharedArrayBuffer(4);
  Atomics.wait(new Int32Array(buffer), 0, 0, milliseconds);
}

function waitForDindSidecar(exec: HostCommandRunner): void {
  const args = [
    'exec',
    DIND_SIDECAR_CONTAINER_NAME,
    'sh',
    '-lc',
    `DOCKER_HOST=${DOCKER_CAPABLE_DOCKER_HOST} docker version >/dev/null`,
  ];
  let lastError: unknown;
  for (let attempt = 0; attempt < 30; attempt += 1) {
    try {
      exec('docker', args, {stdio: ['ignore', 'pipe', 'pipe']});
      return;
    } catch (error) {
      lastError = error;
      sleepSync(500);
    }
  }
  throw new Error(
    `Timed out waiting for Docker-capable Sandcastle sidecar ${DIND_SIDECAR_CONTAINER_NAME} to accept Docker API connections.` +
      (lastError ? `\n${commandFailureText(lastError)}` : ''),
  );
}

function verifyDindSidecarWorktreePath(exec: HostCommandRunner): void {
  try {
    exec(
      'docker',
      [
        'exec',
        DIND_SIDECAR_CONTAINER_NAME,
        'sh',
        '-lc',
        `test -d ${DOCKER_CAPABLE_WORKTREE_PATH}`,
      ],
      {stdio: ['ignore', 'pipe', 'pipe']},
    );
  } catch (error) {
    const details = commandFailureText(error);
    throw new Error(
      `Docker-capable Sandcastle sidecar cannot see the worktree at ${DOCKER_CAPABLE_WORKTREE_PATH}.` +
        (details ? `\n${details}` : ''),
    );
  }
}

function verifyAgentWorktreeMountPath(
  createOptions: BindMountCreateOptions,
): void {
  const worktreeMount = createOptions.mounts.find(
    (mount) => mount.hostPath === createOptions.worktreePath,
  );

  if (
    worktreeMount &&
    worktreeMount.sandboxPath !== DOCKER_CAPABLE_WORKTREE_PATH
  ) {
    throw new Error(
      `Docker-capable Sandcastle requires the agent worktree at ${DOCKER_CAPABLE_WORKTREE_PATH}, but the provider would mount it at ${worktreeMount.sandboxPath}.`,
    );
  }
}
