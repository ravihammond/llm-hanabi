import {
  execFile as nodeExecFile,
  execFileSync as nodeExecFileSync,
  spawn as nodeSpawn,
  type StdioOptions,
} from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

import {
  createBindMountSandboxProvider,
  type BindMountCreateOptions,
  type BindMountSandboxHandle,
  type ExecResult,
  type InteractiveExecOptions,
} from '@ai-hero/sandcastle';

export * from './provider-old.mts';

export const DOCKER_COMPOSE_HOST_WORKTREE_ENV =
  'SANDCASTLE_HOST_WORKTREE_PATH';
export const DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV =
  'SANDCASTLE_CONTAINER_WORKTREE_PATH';

const DEFAULT_SANDBOX_HOMEDIR = '/home/agent';
const DEFAULT_SERVICE_NAME = 'agent';
const DEFAULT_OUTPUT_TAIL_CHARS = 64 * 1024;
const DEFAULT_COMPOSE_WORKING_DIRECTORY = fileURLToPath(
  new URL('.', import.meta.url),
);

interface DockerComposeCommandOutput {
  readonly stdout: string;
  readonly stderr: string;
}

interface DockerComposeCommandOptions {
  readonly cwd?: string;
  readonly env?: NodeJS.ProcessEnv;
}

interface DockerComposeDriver {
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

export interface DockerComposeOptions {
  /** One or more Compose files passed to `docker compose --file`. */
  readonly composeFile?: string | readonly string[];
  /** Optional Compose project name; omit when the Compose file declares `name:`. */
  readonly projectName?: string;
  /** Service whose resolved container receives Sandcastle exec/copy commands. Defaults to `agent`. */
  readonly serviceName?: string;
  /** Provider environment merged with Sandcastle create-time environment. */
  readonly env?: Record<string, string>;
  /** Sandbox home used for resolving relative mount targets. */
  readonly sandboxHomedir?: string;
  /** Maximum retained output tail when line streaming is enabled. */
  readonly maxOutputTailChars?: number;
}

class BoundedTail {
  private readonly items: string[] = [];
  private totalChars = 0;

  constructor(
    private readonly maxChars: number,
    private readonly separator: string,
  ) { }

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
        { cwd: options?.cwd, env: options?.env, maxBuffer: 10 * 1024 * 1024 },
        (error, stdout, stderr) => {
          if (error) {
            Object.assign(error, { stdout, stderr });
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
      cwd: options?.cwd,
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
export function dockerCompose(options: DockerComposeOptions = {}) {
  const driver = defaultDriver;
  const serviceName = options.serviceName ?? DEFAULT_SERVICE_NAME;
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
      const composeEnv = runtimeComposeEnv(options.env, createOptions, {
        worktreePath,
      });
      const composeArgs = baseComposeArgs(options);
      const composeWorkingDirectory = defaultComposeWorkingDirectory(options);

      let composeStartupAttempted = false;
      try {
        await stopComposeProject(
          driver,
          composeArgs,
          composeEnv,
          composeWorkingDirectory,
        );
        composeStartupAttempted = true;
        await driver.exec(
          'docker',
          [...composeArgs, 'up', '--wait', '--remove-orphans'],
          {
            cwd: composeWorkingDirectory,
            env: composeEnv,
          },
        );

        const agentContainerId = await resolveServiceContainerId(
          driver,
          composeArgs,
          serviceName,
          composeEnv,
          composeWorkingDirectory,
        );

        const unregisterShutdown = registerShutdown(() => {
          stopComposeProjectSync(
            driver,
            composeArgs,
            composeEnv,
            composeWorkingDirectory,
          );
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
            await stopComposeProject(
              driver,
              composeArgs,
              composeEnv,
              composeWorkingDirectory,
            );
          },
        };
      } catch (error) {
        if (composeStartupAttempted) {
          await stopComposeProject(
            driver,
            composeArgs,
            composeEnv,
            composeWorkingDirectory,
          ).catch(() => undefined);
        }
        throw error;
      }
    },
  });
}

function baseComposeArgs(options: DockerComposeOptions): string[] {
  const args = ['compose'];
  if (options.projectName !== undefined) {
    args.push('--project-name', options.projectName);
  }
  if (options.composeFile !== undefined) {
    const files = Array.isArray(options.composeFile)
      ? options.composeFile
      : [options.composeFile];
    for (const file of files) {
      args.push('--file', file);
    }
  }
  return args;
}

function defaultComposeWorkingDirectory(
  options: DockerComposeOptions,
): string | undefined {
  return options.composeFile === undefined
    ? DEFAULT_COMPOSE_WORKING_DIRECTORY
    : undefined;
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

function runtimeComposeEnv(
  providerEnv: Record<string, string> | undefined,
  createOptions: BindMountCreateOptions,
  runtime: {
    readonly worktreePath: string;
  },
): NodeJS.ProcessEnv {
  return cleanEnv({
    ...process.env,
    ...providerEnv,
    ...createOptions.env,
    [DOCKER_COMPOSE_HOST_WORKTREE_ENV]: createOptions.worktreePath,
    [DOCKER_COMPOSE_CONTAINER_WORKTREE_ENV]: runtime.worktreePath,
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
  cwd: string | undefined,
): Promise<string> {
  let result: DockerComposeCommandOutput;
  try {
    result = await driver.exec(
      'docker',
      [...composeArgs, 'ps', '--quiet', serviceName],
      { cwd, env },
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
      const rl = createInterface({ input: proc.stdout });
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
): Promise<{ exitCode: number }> {
  return new Promise((resolve, reject) => {
    const dockerArgs = ['exec'];
    if ('isTTY' in options.stdin && (options.stdin as { isTTY?: boolean }).isTTY) {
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
      resolve({ exitCode: code ?? 0 });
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
  cwd: string | undefined,
): Promise<void> {
  await driver.exec('docker', [...composeArgs, 'down', '--remove-orphans'], {
    cwd,
    env,
  });
}

function stopComposeProjectSync(
  driver: DockerComposeDriver,
  composeArgs: readonly string[],
  env: NodeJS.ProcessEnv,
  cwd: string | undefined,
): void {
  driver.execSync('docker', [...composeArgs, 'down', '--remove-orphans'], {
    cwd,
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
