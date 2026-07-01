import {
  execFile as nodeExecFile,
  execFileSync as nodeExecFileSync,
  spawn as nodeSpawn,
  type StdioOptions,
} from 'node:child_process';
import {mkdirSync} from 'node:fs';
import {homedir} from 'node:os';
import path from 'node:path';
import {createInterface} from 'node:readline';

import {
  createBindMountSandboxProvider,
  type BindMountCreateOptions,
  type BindMountSandboxHandle,
  type ExecResult,
  type InteractiveExecOptions,
} from '@ai-hero/sandcastle';
import type {MountConfig} from '@ai-hero/sandcastle';

export * from './provider-old.mts';

export const DOCKER_COMPOSE_HOST_WORKTREE_ENV =
  'SANDCASTLE_HOST_WORKTREE_PATH';
export const DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV =
  'SANDCASTLE_CONTAINER_WORKTREE_PATH';
export const DOCKER_COMPOSE_MOUNTS_ENV = 'SANDCASTLE_MOUNTS_JSON';

const DEFAULT_SANDBOX_HOMEDIR = '/home/agent';
const DEFAULT_OUTPUT_TAIL_CHARS = 64 * 1024;
const PUBLIC_DOCKER_CONFIG_DIR = '/tmp/sandcastle-public-docker-config';

export interface DockerComposeCommandOutput {
  readonly stdout: string;
  readonly stderr: string;
}

export interface DockerComposeCommandOptions {
  readonly env?: NodeJS.ProcessEnv;
}

export interface DockerComposeDriver {
  exec(
    command: string,
    args: readonly string[],
    options?: DockerComposeCommandOptions,
  ): Promise<DockerComposeCommandOutput>;
  execSync(
    command: string,
    args: readonly string[],
    options?: DockerComposeCommandOptions,
  ): void;
  spawn(
    command: string,
    args: readonly string[],
    options: {
      readonly stdio: StdioOptions;
      readonly env?: NodeJS.ProcessEnv;
    },
  ): ReturnType<typeof nodeSpawn>;
}

export interface DockerComposeReadinessOptions {
  /** Service to run the readiness command in; defaults to the target service. */
  readonly serviceName?: string;
  /** Shell command that must exit successfully before the provider returns. */
  readonly command: string;
  /** Total time to keep retrying the readiness command. Defaults to 30 seconds. */
  readonly timeoutMs?: number;
  /** Delay between readiness attempts. Defaults to 500ms. */
  readonly intervalMs?: number;
}

export interface DockerComposeOptions {
  /** One or more Compose files passed to `docker compose --file`. */
  readonly composeFile: string | readonly string[];
  /** Deterministic Compose project name passed to `docker compose`. */
  readonly projectName: string;
  /** Service whose resolved container receives Sandcastle exec/copy commands. */
  readonly serviceName: string;
  /** Provider environment merged with Sandcastle create-time environment. */
  readonly env?: Record<string, string>;
  /** Additional mount metadata exposed to Compose as JSON environment. */
  readonly mounts?: readonly MountConfig[];
  /** Exact container names to remove before startup. No implicit replacement. */
  readonly replaceContainers?: readonly string[];
  /** Optional readiness command run after Compose startup. */
  readonly readiness?: DockerComposeReadinessOptions;
  /** Public images to pre-pull without host registry credential helpers. */
  readonly publicPullImages?: readonly string[];
  /** Sandbox home used for resolving relative mount targets. */
  readonly sandboxHomedir?: string;
  /** Maximum retained output tail when line streaming is enabled. */
  readonly maxOutputTailChars?: number;
  /** Injectable host command driver, mainly for focused provider tests. */
  readonly driver?: DockerComposeDriver;
}

interface ResolvedMount {
  readonly hostPath: string;
  readonly sandboxPath: string;
  readonly readonly?: boolean;
}

class BoundedTail {
  private readonly items: string[] = [];
  private totalChars = 0;

  constructor(
    private readonly maxChars: number,
    private readonly separator: string,
  ) {}

  push(item: string): void {
    const bounded =
      item.length > this.maxChars ? item.slice(item.length - this.maxChars) : item;
    this.totalChars +=
      bounded.length + (this.items.length > 0 ? this.separator.length : 0);
    this.items.push(bounded);

    while (this.totalChars > this.maxChars && this.items.length > 1) {
      const dropped = this.items.shift();
      if (dropped !== undefined) {
        this.totalChars -= dropped.length + this.separator.length;
      }
    }
  }

  toString(): string {
    return this.items.join(this.separator);
  }
}

const defaultDriver: DockerComposeDriver = {
  exec: (command, args, options) =>
    new Promise((resolve, reject) => {
      nodeExecFile(
        command,
        [...args],
        {env: options?.env, maxBuffer: 10 * 1024 * 1024},
        (error, stdout, stderr) => {
          if (error) {
            reject(error);
            return;
          }
          resolve({
            stdout: stdout.toString(),
            stderr: stderr.toString(),
          });
        },
      );
    }),
  execSync: (command, args, options) => {
    nodeExecFileSync(command, [...args], {
      env: options?.env,
      stdio: 'ignore',
    });
  },
  spawn: (command, args, options) => nodeSpawn(command, [...args], options),
};

/**
 * Creates a generic Docker Compose backed Sandcastle bind-mount provider.
 *
 * The provider lets Compose own the project lifecycle while Sandcastle commands
 * are still executed via `docker exec` inside the configured agent service.
 */
export function dockerCompose(options: DockerComposeOptions) {
  const driver = options.driver ?? defaultDriver;
  const sandboxHomedir = options.sandboxHomedir ?? DEFAULT_SANDBOX_HOMEDIR;
  const maxOutputTailChars =
    options.maxOutputTailChars ?? DEFAULT_OUTPUT_TAIL_CHARS;

  return createBindMountSandboxProvider({
    name: 'docker-compose',
    env: options.env,
    sandboxHomedir,
    create: async (
      createOptions: BindMountCreateOptions,
    ): Promise<BindMountSandboxHandle> => {
      const worktreePath = resolveWorktreePath(createOptions);
      const mounts = [
        ...createOptions.mounts,
        ...resolveUserMounts(
          options.mounts ?? [],
          createOptions.worktreePath,
          worktreePath,
          sandboxHomedir,
        ),
      ];
      const composeEnv = runtimeComposeEnv(options.env, createOptions, {
        worktreePath,
        mounts,
      });
      const composeArgs = baseComposeArgs(options);

      await ensurePublicImagesPulled(
        driver,
        options.publicPullImages ?? [],
        composeEnv,
      );

      const replacementContainers = options.replaceContainers ?? [];
      const existingContainers =
        replacementContainers.length > 0
          ? await listDockerContainerNames(driver, composeEnv)
          : new Set<string>();
      for (const containerName of replacementContainers) {
        if (existingContainers.has(containerName)) {
          await driver.exec('docker', ['rm', '-f', containerName], {
            env: composeEnv,
          });
        }
      }

      let composeStartupAttempted = false;
      try {
        composeStartupAttempted = true;
        await driver.exec('docker', [...composeArgs, 'up', '-d'], {
          env: composeEnv,
        });

        const agentContainerId = await resolveServiceContainerId(
          driver,
          composeArgs,
          options.serviceName,
          composeEnv,
        );

        if (options.readiness !== undefined) {
          await waitForReadiness(
            driver,
            composeArgs,
            options.serviceName,
            agentContainerId,
            options.readiness,
            composeEnv,
          );
        }

        const unregisterShutdown = registerShutdown(() => {
          stopComposeProjectSync(driver, composeArgs, composeEnv);
        });
        let closed = false;

        return {
          worktreePath,

          exec: (command, execOptions) =>
            runDockerExec(
              driver,
              agentContainerId,
              command,
              execOptions,
              composeEnv,
              maxOutputTailChars,
            ),

          interactiveExec: (args, execOptions) =>
            runInteractiveDockerExec(
              driver,
              agentContainerId,
              args,
              execOptions,
              composeEnv,
            ),

          copyFileIn: (hostPath, sandboxPath) =>
            copyFileIn(driver, agentContainerId, hostPath, sandboxPath, composeEnv),

          copyFileOut: (sandboxPath, hostPath) =>
            copyFileOut(driver, agentContainerId, sandboxPath, hostPath, composeEnv),

          close: async () => {
            if (closed) {
              return;
            }
            closed = true;
            unregisterShutdown();
            await stopComposeProject(driver, composeArgs, composeEnv);
          },
        };
      } catch (error) {
        if (composeStartupAttempted) {
          await stopComposeProject(driver, composeArgs, composeEnv).catch(
            () => undefined,
          );
        }
        throw error;
      }
    },
  });
}

function baseComposeArgs(options: DockerComposeOptions): string[] {
  const files = Array.isArray(options.composeFile)
    ? options.composeFile
    : [options.composeFile];
  const args = ['compose', '--project-name', options.projectName];
  for (const file of files) {
    args.push('--file', file);
  }
  return args;
}

function resolveWorktreePath(createOptions: BindMountCreateOptions): string {
  const worktreeMount = createOptions.mounts.find(
    (mount) => mount.hostPath === createOptions.worktreePath,
  );
  if (worktreeMount === undefined) {
    throw new Error(
      `Could not resolve Sandcastle worktree mount for '${createOptions.worktreePath}'.`,
    );
  }
  return worktreeMount.sandboxPath;
}

function resolveUserMounts(
  mounts: readonly MountConfig[],
  hostWorktreePath: string,
  containerWorktreePath: string,
  sandboxHomedir: string,
): ResolvedMount[] {
  return mounts.map((mount) => ({
    hostPath: resolveHostPath(mount.hostPath, hostWorktreePath),
    sandboxPath: resolveSandboxPath(
      mount.sandboxPath,
      containerWorktreePath,
      sandboxHomedir,
    ),
    ...(mount.readonly === undefined ? {} : {readonly: mount.readonly}),
  }));
}

function resolveHostPath(hostPath: string, hostWorktreePath: string): string {
  if (hostPath === '~') {
    return homedir();
  }
  if (hostPath.startsWith('~/')) {
    return path.join(homedir(), hostPath.slice(2));
  }
  if (path.isAbsolute(hostPath)) {
    return hostPath;
  }
  return path.resolve(hostWorktreePath, hostPath);
}

function resolveSandboxPath(
  sandboxPath: string,
  containerWorktreePath: string,
  sandboxHomedir: string,
): string {
  if (sandboxPath === '~') {
    return sandboxHomedir;
  }
  if (sandboxPath.startsWith('~/')) {
    return posixJoin(sandboxHomedir, sandboxPath.slice(2));
  }
  if (sandboxPath.startsWith('/')) {
    return sandboxPath;
  }
  return posixJoin(containerWorktreePath, sandboxPath);
}

function posixJoin(root: string, child: string): string {
  return `${root.replace(/\/+$/, '')}/${child.replace(/^\/+/, '')}`;
}

function runtimeComposeEnv(
  providerEnv: Record<string, string> | undefined,
  createOptions: BindMountCreateOptions,
  runtime: {
    readonly worktreePath: string;
    readonly mounts: readonly ResolvedMount[];
  },
): NodeJS.ProcessEnv {
  return cleanEnv({
    ...process.env,
    ...providerEnv,
    ...createOptions.env,
    [DOCKER_COMPOSE_HOST_WORKTREE_ENV]: createOptions.worktreePath,
    [DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV]: runtime.worktreePath,
    [DOCKER_COMPOSE_MOUNTS_ENV]: JSON.stringify(runtime.mounts),
  });
}

function cleanEnv(env: NodeJS.ProcessEnv): NodeJS.ProcessEnv {
  return Object.fromEntries(
    Object.entries(env).filter((entry): entry is [string, string] => {
      const [, value] = entry;
      return value !== undefined;
    }),
  );
}

async function resolveServiceContainerId(
  driver: DockerComposeDriver,
  composeArgs: readonly string[],
  serviceName: string,
  env: NodeJS.ProcessEnv,
): Promise<string> {
  let result: DockerComposeCommandOutput;
  try {
    result = await driver.exec(
      'docker',
      [...composeArgs, 'ps', '--quiet', serviceName],
      {env},
    );
  } catch (error) {
    const details = commandFailureText(error);
    throw new Error(
      `Could not resolve Docker Compose service container for '${serviceName}'.` +
        (details ? `\n${details}` : ''),
    );
  }
  const containerId = result.stdout
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find(Boolean);
  if (containerId === undefined) {
    throw new Error(
      `Could not resolve Docker Compose service container for '${serviceName}'.`,
    );
  }
  return containerId;
}

async function listDockerContainerNames(
  driver: DockerComposeDriver,
  env: NodeJS.ProcessEnv,
): Promise<Set<string>> {
  const result = await driver.exec(
    'docker',
    ['ps', '-a', '--format', '{{.Names}}'],
    {env},
  );
  return new Set(
    result.stdout
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean),
  );
}

async function ensurePublicImagesPulled(
  driver: DockerComposeDriver,
  imageNames: readonly string[],
  env: NodeJS.ProcessEnv,
): Promise<void> {
  for (const imageName of imageNames) {
    if (await dockerImageExists(driver, imageName, env)) {
      continue;
    }
    await pullPublicDockerImage(driver, imageName, env);
  }
}

async function dockerImageExists(
  driver: DockerComposeDriver,
  imageName: string,
  env: NodeJS.ProcessEnv,
): Promise<boolean> {
  try {
    await driver.exec(
      'docker',
      ['image', 'inspect', imageName, '--format', '{{.Id}}'],
      {env},
    );
    return true;
  } catch (error) {
    const details = commandFailureText(error);
    if (/no such (image|object)|not found/i.test(details)) {
      return false;
    }
    throw new Error(
      `Could not inspect Docker image '${imageName}'.` +
        (details ? `\n${details}` : ''),
    );
  }
}

async function pullPublicDockerImage(
  driver: DockerComposeDriver,
  imageName: string,
  env: NodeJS.ProcessEnv,
): Promise<void> {
  const publicEnv = await publicDockerCliEnv(driver, env);
  try {
    await driver.exec('docker', ['pull', imageName], {env: publicEnv});
  } catch (error) {
    const details = commandFailureText(error);
    throw new Error(
      `Could not pull public Docker image '${imageName}' without host registry credentials.` +
        (details ? `\n${details}` : ''),
    );
  }
}

async function publicDockerCliEnv(
  driver: DockerComposeDriver,
  env: NodeJS.ProcessEnv,
): Promise<NodeJS.ProcessEnv> {
  mkdirSync(PUBLIC_DOCKER_CONFIG_DIR, {recursive: true});
  const publicEnv = {
    ...env,
    DOCKER_CONFIG: PUBLIC_DOCKER_CONFIG_DIR,
    DOCKER_CONTEXT: undefined,
  };
  if (!publicEnv.DOCKER_HOST) {
    publicEnv.DOCKER_HOST = await resolveActiveDockerHost(driver, env);
  }
  return cleanEnv(publicEnv);
}

async function resolveActiveDockerHost(
  driver: DockerComposeDriver,
  env: NodeJS.ProcessEnv,
): Promise<string> {
  let result: DockerComposeCommandOutput;
  try {
    result = await driver.exec(
      'docker',
      ['context', 'inspect', '--format', '{{json .Endpoints.docker.Host}}'],
      {env},
    );
  } catch (error) {
    const details = commandFailureText(error);
    throw new Error(
      'Could not resolve the active Docker context endpoint for public image pulls.' +
        (details ? `\n${details}` : ''),
    );
  }

  const rawHost = result.stdout.trim();
  const host = parseDockerContextHost(rawHost);
  if (!host) {
    throw new Error(
      'Could not resolve the active Docker context endpoint for public image pulls.',
    );
  }
  return host;
}

function parseDockerContextHost(rawHost: string): string {
  try {
    const parsed = JSON.parse(rawHost) as unknown;
    return typeof parsed === 'string' ? parsed.trim() : '';
  } catch {
    return rawHost.trim();
  }
}

async function waitForReadiness(
  driver: DockerComposeDriver,
  composeArgs: readonly string[],
  defaultServiceName: string,
  defaultContainerId: string,
  readiness: DockerComposeReadinessOptions,
  env: NodeJS.ProcessEnv,
): Promise<void> {
  const serviceName = readiness.serviceName ?? defaultServiceName;
  const containerId =
    serviceName === defaultServiceName
      ? defaultContainerId
      : await resolveServiceContainerId(driver, composeArgs, serviceName, env);
  const timeoutMs = readiness.timeoutMs ?? 30_000;
  const intervalMs = readiness.intervalMs ?? 500;
  const deadline = Date.now() + timeoutMs;
  let lastError: unknown;

  do {
    try {
      await driver.exec(
        'docker',
        ['exec', containerId, 'sh', '-c', readiness.command],
        {env},
      );
      return;
    } catch (error) {
      lastError = error;
      if (Date.now() >= deadline) {
        break;
      }
      await sleep(intervalMs);
    }
  } while (true);

  throw new Error(
    `Timed out waiting for Docker Compose service '${serviceName}' readiness command to pass.` +
      (lastError ? `\n${commandFailureText(lastError)}` : ''),
  );
}

function runDockerExec(
  driver: DockerComposeDriver,
  containerId: string,
  command: string,
  options: Parameters<BindMountSandboxHandle['exec']>[1],
  env: NodeJS.ProcessEnv,
  maxOutputTailChars: number,
): Promise<ExecResult> {
  const effectiveCommand = options?.sudo ? `sudo ${command}` : command;
  const args = ['exec'];
  if (options?.stdin !== undefined) {
    args.push('-i');
  }
  if (options?.cwd !== undefined) {
    args.push('--workdir', options.cwd);
  }
  args.push(containerId, 'sh', '-c', effectiveCommand);

  return runSpawnedDockerCommand(driver, args, options, env, maxOutputTailChars);
}

function runSpawnedDockerCommand(
  driver: DockerComposeDriver,
  args: readonly string[],
  options: Parameters<BindMountSandboxHandle['exec']>[1],
  env: NodeJS.ProcessEnv,
  maxOutputTailChars: number,
): Promise<ExecResult> {
  return new Promise((resolve, reject) => {
    const proc = driver.spawn('docker', args, {
      stdio: [
        options?.stdin !== undefined ? 'pipe' : 'ignore',
        'pipe',
        'pipe',
      ],
      env,
    });

    let settled = false;
    const rejectOnce = (error: Error) => {
      if (!settled) {
        settled = true;
        reject(error);
      }
    };
    const resolveOnce = (result: ExecResult) => {
      if (!settled) {
        settled = true;
        resolve(result);
      }
    };

    if (options?.stdin !== undefined) {
      proc.stdin?.write(options.stdin);
      proc.stdin?.end();
    }

    proc.on('error', (error) => {
      rejectOnce(new Error(`docker exec failed: ${error.message}`));
    });

    if (options?.onLine) {
      const stdoutTail = new BoundedTail(maxOutputTailChars, '\n');
      const stderrTail = new BoundedTail(maxOutputTailChars, '');
      const rl = createInterface({input: proc.stdout});
      rl.on('line', (line) => {
        stdoutTail.push(line);
        options.onLine?.(line);
      });
      proc.stderr.on('data', (chunk: Buffer) => {
        stderrTail.push(chunk.toString());
      });
      proc.on('close', (code) => {
        resolveOnce({
          stdout: stdoutTail.toString(),
          stderr: stderrTail.toString(),
          exitCode: code ?? 0,
        });
      });
      return;
    }

    const stdoutChunks: string[] = [];
    const stderrChunks: string[] = [];
    proc.stdout.on('data', (chunk: Buffer) => {
      stdoutChunks.push(chunk.toString());
    });
    proc.stderr.on('data', (chunk: Buffer) => {
      stderrChunks.push(chunk.toString());
    });
    proc.on('close', (code) => {
      resolveOnce({
        stdout: stdoutChunks.join(''),
        stderr: stderrChunks.join(''),
        exitCode: code ?? 0,
      });
    });
  });
}

function runInteractiveDockerExec(
  driver: DockerComposeDriver,
  containerId: string,
  args: string[],
  options: InteractiveExecOptions,
  env: NodeJS.ProcessEnv,
): Promise<{exitCode: number}> {
  return new Promise((resolve, reject) => {
    const dockerArgs = ['exec'];
    if ('isTTY' in options.stdin && (options.stdin as {isTTY?: boolean}).isTTY) {
      dockerArgs.push('-it');
    } else {
      dockerArgs.push('-i');
    }
    if (options.cwd !== undefined) {
      dockerArgs.push('--workdir', options.cwd);
    }
    dockerArgs.push(containerId, ...args);

    const proc = driver.spawn('docker', dockerArgs, {
      stdio: [options.stdin, options.stdout, options.stderr] as StdioOptions,
      env,
    });

    proc.on('error', (error: Error) => {
      reject(new Error(`docker exec failed: ${error.message}`));
    });
    proc.on('close', (code: number | null) => {
      resolve({exitCode: code ?? 0});
    });
  });
}

async function copyFileIn(
  driver: DockerComposeDriver,
  containerId: string,
  hostPath: string,
  sandboxPath: string,
  env: NodeJS.ProcessEnv,
): Promise<void> {
  await driver.exec('docker', ['cp', hostPath, `${containerId}:${sandboxPath}`], {
    env,
  });
}

async function copyFileOut(
  driver: DockerComposeDriver,
  containerId: string,
  sandboxPath: string,
  hostPath: string,
  env: NodeJS.ProcessEnv,
): Promise<void> {
  await driver.exec('docker', ['cp', `${containerId}:${sandboxPath}`, hostPath], {
    env,
  });
}

async function stopComposeProject(
  driver: DockerComposeDriver,
  composeArgs: readonly string[],
  env: NodeJS.ProcessEnv,
): Promise<void> {
  await driver.exec('docker', [...composeArgs, 'down', '--remove-orphans'], {
    env,
  });
}

function stopComposeProjectSync(
  driver: DockerComposeDriver,
  composeArgs: readonly string[],
  env: NodeJS.ProcessEnv,
): void {
  driver.execSync('docker', [...composeArgs, 'down', '--remove-orphans'], {
    env,
  });
}

type ShutdownCallback = () => void;

const shutdownCallbacks = new Set<ShutdownCallback>();
let shutdownListenersInstalled = false;

function runShutdownCallbacks(): void {
  for (const callback of shutdownCallbacks) {
    try {
      callback();
    } catch {
      // Best effort during process shutdown.
    }
  }
}

function handleProcessExit(): void {
  runShutdownCallbacks();
}

function handleProcessSignal(): void {
  detachShutdownListeners();
  runShutdownCallbacks();
  process.exit(1);
}

function attachShutdownListeners(): void {
  if (shutdownListenersInstalled) {
    return;
  }
  shutdownListenersInstalled = true;
  process.on('exit', handleProcessExit);
  process.on('SIGINT', handleProcessSignal);
  process.on('SIGTERM', handleProcessSignal);
}

function detachShutdownListeners(): void {
  if (!shutdownListenersInstalled) {
    return;
  }
  shutdownListenersInstalled = false;
  process.removeListener('exit', handleProcessExit);
  process.removeListener('SIGINT', handleProcessSignal);
  process.removeListener('SIGTERM', handleProcessSignal);
}

function registerShutdown(callback: ShutdownCallback): () => void {
  shutdownCallbacks.add(callback);
  attachShutdownListeners();

  let active = true;
  return () => {
    if (!active) {
      return;
    }
    active = false;
    shutdownCallbacks.delete(callback);
    if (shutdownCallbacks.size === 0) {
      detachShutdownListeners();
    }
  };
}

function sleep(milliseconds: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, milliseconds));
}

function commandFailureText(error: unknown): string {
  if (typeof error !== 'object' || error === null) {
    return String(error);
  }
  const failure = error as {
    readonly message?: unknown;
    readonly stderr?: unknown;
    readonly stdout?: unknown;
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
