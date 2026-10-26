/**
 * Docker-compose sandbox provider - wraps a user-managed `docker-compose.yml`
 * into a SandboxProvider.
 *
 * Sandcastle delegates container configuration (image, networks, GPUs,
 * resource limits, dependent services) to the compose file. It only injects
 * the per-run worktree bind mount, workdir, and env vars, then invokes
 * `docker compose run -d`.
 *
 * Usage:
 *   import { dockerCompose } from "sandcastle/sandboxes/docker-compose";
 *   await run({
 *     agent: claudeCode("claude-opus-4-6"),
 *     sandbox: dockerCompose({ submodules: "recursive" }),
 *   });
 */

import {
  execFile,
  execFileSync,
  spawn,
  type StdioOptions,
} from "node:child_process";
import { randomUUID } from "node:crypto";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import {
  isAbsolute,
  join,
  posix as posixPath,
  resolve as resolvePath,
} from "node:path";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";
import { Effect } from "effect";
import {
  removeContainer,
  startContainer,
  stopProject,
} from "./DockerComposeLifecycle.ts";

const SANDBOX_REPO_DIR = "/home/agent/workspace";
const DEFAULT_SERVICE_NAME = "agent";
const DEFAULT_SUBMODULE_TIMEOUT_MS = 300_000;
const DEFAULT_COMPOSE_FILE = "compose.yaml";
const DEFAULT_COMPOSE_DIRECTORY = resolvePath(
  fileURLToPath(new URL(".", import.meta.url)),
);

interface ExecResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly exitCode: number;
}

interface InteractiveExecOptions {
  readonly stdin: NodeJS.ReadableStream;
  readonly stdout: NodeJS.WritableStream;
  readonly stderr: NodeJS.WritableStream;
  readonly cwd?: string;
}

interface BindMountCreateOptions {
  readonly worktreePath: string;
  readonly hostRepoPath: string;
  readonly mounts: Array<{
    hostPath: string;
    sandboxPath: string;
    readonly?: boolean;
  }>;
  readonly env: Record<string, string>;
}

interface BindMountSandboxHandle {
  readonly worktreePath: string;
  exec(
    command: string,
    options?: {
      onLine?: (line: string) => void;
      cwd?: string;
      sudo?: boolean;
      stdin?: string;
    },
  ): Promise<ExecResult>;
  interactiveExec?(
    args: string[],
    options: InteractiveExecOptions,
  ): Promise<{ exitCode: number }>;
  copyFileIn(hostPath: string, sandboxPath: string): Promise<void>;
  copyFileOut(sandboxPath: string, hostPath: string): Promise<void>;
  /** Refresh provider-owned prerequisites immediately before synchronization. */
  prepareForSyncOut?(): Promise<void>;
  /** Detach automatic process-exit cleanup while keeping explicit close(). */
  preserve?(): Promise<void>;
  close(): Promise<void>;
}

interface SandboxProvider {
  readonly tag: "bind-mount";
  readonly name: string;
  readonly env: Record<string, string>;
  readonly sandboxHomedir: string | undefined;
  create(options: BindMountCreateOptions): Promise<BindMountSandboxHandle>;
}

interface MountConfig {
  readonly hostPath: string;
  readonly sandboxPath: string;
  readonly readonly?: boolean;
}

export type DockerComposeSubmoduleMode = "auto" | "always";
export type DockerComposeSubmoduleHeadMode = "allow" | "skip" | "error";

export type DockerComposeSubmoduleOptions =
  | "recursive"
  | {
      readonly mode?: DockerComposeSubmoduleMode;
      readonly recursive?: boolean;
      readonly sync?: boolean;
      readonly jobs?: number;
      readonly timeoutMs?: number;
      readonly verify?: boolean;
      readonly onHead?: DockerComposeSubmoduleHeadMode;
    };

interface NormalizedSubmoduleOptions {
  readonly mode: DockerComposeSubmoduleMode;
  readonly recursive: boolean;
  readonly sync: boolean;
  readonly jobs?: number;
  readonly timeoutMs: number;
  readonly verify: boolean;
  readonly onHead: DockerComposeSubmoduleHeadMode;
}

const createBindMountSandboxProvider = (config: {
  readonly name: string;
  readonly env?: Record<string, string>;
  readonly sandboxHomedir?: string;
  readonly create: (
    options: BindMountCreateOptions,
  ) => Promise<BindMountSandboxHandle>;
}): SandboxProvider => ({
  tag: "bind-mount",
  name: config.name,
  env: config.env ?? {},
  sandboxHomedir: config.sandboxHomedir,
  create: config.create,
});

const expandTilde = (path: string, homeDirPath?: string): string => {
  const home = homeDirPath ?? homedir();
  if (path === "~") return home;
  if (path.startsWith("~/") || path.startsWith("~\\")) {
    return `${home}/${path.slice(2)}`;
  }
  return path;
};

const resolveHostPath = (hostPath: string): string => {
  const expanded = expandTilde(hostPath);
  return isAbsolute(expanded) ? expanded : resolvePath(process.cwd(), expanded);
};

const resolveSandboxPath = (
  sandboxPath: string,
  sandboxHomedir?: string,
): string => {
  const hasTilde =
    sandboxPath === "~" ||
    sandboxPath.startsWith("~/") ||
    sandboxPath.startsWith("~\\");
  if (hasTilde && sandboxHomedir === undefined) {
    throw new Error(
      `sandboxPath "${sandboxPath}" contains a tilde but the provider has no sandboxHomedir set`,
    );
  }
  const expanded = hasTilde
    ? expandTilde(sandboxPath, sandboxHomedir)
    : sandboxPath;
  return isAbsolute(expanded)
    ? expanded
    : resolvePath(SANDBOX_REPO_DIR, expanded);
};

const resolveUserMounts = (
  mounts: readonly MountConfig[],
  sandboxHomedir?: string,
): Array<{ hostPath: string; sandboxPath: string; readonly?: boolean }> =>
  mounts.map((mount) => {
    const resolvedHostPath = resolveHostPath(mount.hostPath);

    if (!existsSync(resolvedHostPath)) {
      throw new Error(
        `Mount hostPath does not exist: ${mount.hostPath}` +
          (mount.hostPath !== resolvedHostPath
            ? ` (resolved to ${resolvedHostPath})`
            : ""),
      );
    }

    return {
      hostPath: resolvedHostPath,
      sandboxPath: resolveSandboxPath(mount.sandboxPath, sandboxHomedir),
      ...(mount.readonly ? { readonly: true } : {}),
    };
  });

export interface DockerComposeOptions {
  /**
   * Path to the compose file. Resolved against `process.cwd()` if relative.
   * When omitted, defaults to `compose.yaml` in this provider's directory.
   *
   * Common values for override callers: `"docker-compose.yml"`,
   * `".sandcastle/docker-compose.yml"`.
   */
  readonly composeFile?: string;
  /**
   * Service name from the compose file to run. Defaults to `"agent"`.
   */
  readonly serviceName?: string;
  /**
   * Project directory passed to `docker compose --project-directory`.
   * When omitted, defaults to this provider's directory for the default
   * Compose file and `process.cwd()` for explicit Compose files. Relative
   * paths inside the compose file resolve against this directory.
   */
  readonly projectDirectory?: string;
  /**
   * Compose project name (`-p` flag). When omitted, the provider supplies a
   * unique per-run Sandcastle name. Pass an explicit value only when the caller
   * intentionally wants to share a Compose project.
   */
  readonly projectName?: string;
  /**
   * Docker container name passed to `docker compose run --name`. When omitted,
   * the provider supplies a unique per-run Sandcastle name.
   */
  readonly containerName?: string;
  /**
   * Mount the Sandcastle worktree at the same absolute path inside the sandbox.
   * This keeps bind mounts compatible with host-daemon Docker access because
   * Docker resolves bind sources on the daemon host, not the client container.
   */
  readonly mountWorktreeAtHostPath?: boolean;
  /**
   * Additional host directories to bind-mount into the sandbox.
   *
   * Each entry specifies a `hostPath` (tilde-expanded) and `sandboxPath`.
   * If `hostPath` does not exist, sandbox creation fails with a clear error.
   *
   * These are merged with the worktree bind mount sandcastle injects.
   * For mounts that should be visible to dependent services, declare them
   * in the compose file instead.
   */
  readonly mounts?: readonly MountConfig[];
  /**
   * Additional Compose services that should receive the live Sandcastle
   * worktree bind mount. The one-off agent service always receives the
   * worktree through `docker compose run -v`.
   */
  readonly worktreeMountServices?: readonly string[];
  /**
   * Optional Git submodule preparation to run in the host-side Sandcastle
   * worktree before Compose starts. Disabled by default because it may fetch
   * from remotes or need credentials.
   */
  readonly submodules?: DockerComposeSubmoduleOptions;
  /** Environment variables injected by this provider. Merged at launch time with env resolver and agent provider env. */
  readonly env?: Record<string, string>;
  /** Supplementary groups to add to the one-off Compose agent container. */
  readonly groups?: readonly (string | number)[];
}

/**
 * Create a docker-compose sandbox provider.
 *
 * The returned provider invokes `docker compose run -d` against the configured
 * service. The compose file owns image, networks, GPU reservations, resource
 * limits, and dependent services; sandcastle only injects the worktree mount
 * and workdir.
 */
export const dockerCompose = (
  options?: DockerComposeOptions,
): SandboxProvider => {
  const serviceName = options?.serviceName ?? DEFAULT_SERVICE_NAME;
  const sandboxHomedir = "/home/agent";
  const worktreeMountServices = effectiveWorktreeMountServices(
    options?.worktreeMountServices ?? [],
    serviceName,
  );
  const userMounts = options?.mounts
    ? resolveUserMounts(options.mounts, sandboxHomedir)
    : [];
  const submoduleOptions = normalizeSubmoduleOptions(options?.submodules);

  const explicitComposeFile = options?.composeFile;
  const hasExplicitComposeFile = explicitComposeFile !== undefined;
  const composeFile = hasExplicitComposeFile
    ? isAbsolute(explicitComposeFile)
      ? explicitComposeFile
      : resolvePath(process.cwd(), explicitComposeFile)
    : DEFAULT_COMPOSE_FILE;
  const resolvedComposeFile = hasExplicitComposeFile
    ? composeFile
    : join(DEFAULT_COMPOSE_DIRECTORY, DEFAULT_COMPOSE_FILE);
  const projectDirectory =
    options?.projectDirectory ??
    (hasExplicitComposeFile ? process.cwd() : DEFAULT_COMPOSE_DIRECTORY);
  const composeCwd = hasExplicitComposeFile
    ? undefined
    : DEFAULT_COMPOSE_DIRECTORY;

  if (!existsSync(resolvedComposeFile)) {
    throw new Error(
      `Compose file does not exist: ${options?.composeFile ?? DEFAULT_COMPOSE_FILE} (resolved to ${resolvedComposeFile})`,
    );
  }

  return createBindMountSandboxProvider({
    name: "docker-compose",
    env: options?.env,
    sandboxHomedir,
    create: async (
      createOptions: BindMountCreateOptions,
    ): Promise<BindMountSandboxHandle> => {
      const containerName =
        options?.containerName ?? `sandcastle-${randomUUID()}`;
      const projectName = options?.projectName ?? containerName;

      const worktreeMount = createOptions.mounts.find(
        (mount) =>
          resolvePath(mount.hostPath) ===
          resolvePath(createOptions.worktreePath),
      );
      if (
        options?.mountWorktreeAtHostPath === true &&
        process.platform === 'win32'
      ) {
        throw new Error(
          'mountWorktreeAtHostPath requires a POSIX host path; ' +
            'use the explicit sandboxPath mapping on Windows.',
        );
      }
      const sandboxWorktreePath =
        options?.mountWorktreeAtHostPath === true
          ? createOptions.worktreePath
          : (worktreeMount?.sandboxPath ?? SANDBOX_REPO_DIR);
      if (!posixPath.isAbsolute(sandboxWorktreePath)) {
        throw new Error(
          `Sandbox worktree path must be POSIX-absolute: ${sandboxWorktreePath}`,
        );
      }

      if (options?.projectName !== undefined) {
        await Effect.runPromise(
          stopProject({
            composeFiles: [composeFile],
            projectDirectory,
            cwd: composeCwd,
            projectName,
          }),
        );
        if (options.containerName !== undefined) {
          await Effect.runPromise(removeContainer(containerName));
        }
      }

      await prepareSubmodulesQueued(
        submoduleOptions,
        createOptions.worktreePath,
        createOptions.hostRepoPath,
      );

      const sandcastleMounts = createOptions.mounts.map((mount) =>
        mount.hostPath === createOptions.worktreePath &&
        options?.mountWorktreeAtHostPath === true
          ? { ...mount, sandboxPath: createOptions.worktreePath }
          : mount,
      );
      const allMounts = [...sandcastleMounts, ...userMounts];
      const volumeMounts = allMounts.map((m) => ({
        hostPath: m.hostPath,
        sandboxPath: m.sandboxPath,
        readonly: m.readonly,
      }));

      let runtimeOverride:
        | { readonly composeFile: string; readonly cleanup: () => void }
        | undefined;
      let composeFiles = [composeFile];

      try {
        runtimeOverride = createRuntimeOverride(
          serviceName,
          options?.groups ?? [],
          {
            services: worktreeMountServices,
            hostWorktreePath: createOptions.worktreePath,
            sandboxWorktreePath,
          },
        );
        composeFiles = [
          composeFile,
          ...(runtimeOverride ? [runtimeOverride.composeFile] : []),
        ];

        await Effect.runPromise(
          startContainer(
            containerName,
            serviceName,
            {
              ...createOptions.env,
              HOME: "/home/agent",
            },
            {
              volumeMounts,
              workdir: sandboxWorktreePath,
              composeFiles,
              projectDirectory,
              cwd: composeCwd,
              projectName,
            },
          ),
        );

        await refreshContainerGitSafeDirectories(
          containerName,
          createOptions.worktreePath,
          sandboxWorktreePath,
          submoduleOptions?.timeoutMs ?? DEFAULT_SUBMODULE_TIMEOUT_MS,
        );
      } catch (error) {
        await Effect.runPromise(
          stopProject({
            composeFiles,
            projectDirectory,
            cwd: composeCwd,
            projectName,
          }),
        );
        runtimeOverride?.cleanup();
        const message = error instanceof Error ? error.message : String(error);
        throw new Error(
          `docker compose sandbox startup failed for service '${serviceName}': ${message}`,
        );
      }

      let cleanupStarted = false;
      const removeProcessCleanupListeners = () => {
        process.removeListener("exit", onExit);
        process.removeListener("SIGINT", onSignal);
        process.removeListener("SIGTERM", onSignal);
      };
      const cleanupRuntimeOverride = () => {
        runtimeOverride?.cleanup();
        runtimeOverride = undefined;
      };
      const runSyncCleanupOnce = () => {
        if (cleanupStarted) {
          return;
        }
        cleanupStarted = true;
        removeProcessCleanupListeners();
        try {
          execFileSync("docker", composeDownArgs({
            composeFiles: [composeFile],
            projectDirectory,
            projectName,
          }), {
            cwd: composeCwd,
            stdio: "ignore",
          });
        } catch {
          try {
            execFileSync("docker", ["rm", "-f", containerName], {
              stdio: "ignore",
            });
          } catch {
            /* best-effort */
          }
        }
        cleanupRuntimeOverride();
      };
      const onExit = () => {
        runSyncCleanupOnce();
      };
      const onSignal = () => {
        runSyncCleanupOnce();
        process.exit(1);
      };
      process.on("exit", onExit);
      process.on("SIGINT", onSignal);
      process.on("SIGTERM", onSignal);

      const handle: BindMountSandboxHandle = {
        worktreePath: sandboxWorktreePath,

        prepareForSyncOut: async (): Promise<void> => {
          await refreshContainerGitSafeDirectories(
            containerName,
            createOptions.worktreePath,
            sandboxWorktreePath,
            submoduleOptions?.timeoutMs ?? DEFAULT_SUBMODULE_TIMEOUT_MS,
          );
        },

        preserve: async (): Promise<void> => {
          removeProcessCleanupListeners();
        },

        exec: (
          command: string,
          opts?: {
            onLine?: (line: string) => void;
            cwd?: string;
            sudo?: boolean;
            stdin?: string;
          },
        ): Promise<ExecResult> => {
          const effectiveCommand = opts?.sudo ? `sudo ${command}` : command;
          const args = ["exec"];
          if (opts?.stdin !== undefined) args.push("-i");
          if (opts?.cwd) args.push("-w", opts.cwd);
          args.push(containerName, "sh", "-c", effectiveCommand);

          return new Promise((resolve, reject) => {
            const proc = spawn("docker", args, {
              stdio: [
                opts?.stdin !== undefined ? "pipe" : "ignore",
                "pipe",
                "pipe",
              ],
            });

            if (opts?.stdin !== undefined) {
              proc.stdin!.write(opts.stdin);
              proc.stdin!.end();
            }

            const stdoutChunks: string[] = [];
            const stderrChunks: string[] = [];

            if (opts?.onLine) {
              const onLine = opts.onLine;
              const rl = createInterface({ input: proc.stdout! });
              rl.on("line", (line) => {
                stdoutChunks.push(line);
                onLine(line);
              });
            } else {
              proc.stdout!.on("data", (chunk: Buffer) => {
                stdoutChunks.push(chunk.toString());
              });
            }

            proc.stderr!.on("data", (chunk: Buffer) => {
              stderrChunks.push(chunk.toString());
            });

            proc.on("error", (error) => {
              reject(new Error(`docker exec failed: ${error.message}`));
            });

            proc.on("close", (code) => {
              resolve({
                stdout: stdoutChunks.join(opts?.onLine ? "\n" : ""),
                stderr: stderrChunks.join(""),
                exitCode: code ?? 0,
              });
            });
          });
        },

        interactiveExec: (
          args: string[],
          opts: InteractiveExecOptions,
        ): Promise<{ exitCode: number }> => {
          return new Promise((resolve, reject) => {
            const dockerArgs = ["exec"];
            if (
              "isTTY" in opts.stdin &&
              (opts.stdin as { isTTY?: boolean }).isTTY
            ) {
              dockerArgs.push("-it");
            } else {
              dockerArgs.push("-i");
            }
            if (opts.cwd) dockerArgs.push("-w", opts.cwd);
            dockerArgs.push(containerName, ...args);

            const proc = spawn("docker", dockerArgs, {
              stdio: [opts.stdin, opts.stdout, opts.stderr] as StdioOptions,
            });

            proc.on("error", (error: Error) => {
              reject(new Error(`docker exec failed: ${error.message}`));
            });

            proc.on("close", (code: number | null) => {
              resolve({ exitCode: code ?? 0 });
            });
          });
        },

        copyFileIn: (hostPath: string, sandboxPath: string): Promise<void> =>
          new Promise((resolve, reject) => {
            execFile(
              "docker",
              ["cp", hostPath, `${containerName}:${sandboxPath}`],
              (error) => {
                if (error) {
                  reject(new Error(`docker cp (in) failed: ${error.message}`));
                } else {
                  resolve();
                }
              },
            );
          }),

        copyFileOut: (sandboxPath: string, hostPath: string): Promise<void> =>
          new Promise((resolve, reject) => {
            execFile(
              "docker",
              ["cp", `${containerName}:${sandboxPath}`, hostPath],
              (error) => {
                if (error) {
                  reject(new Error(`docker cp (out) failed: ${error.message}`));
                } else {
                  resolve();
                }
              },
            );
          }),

        close: async (): Promise<void> => {
          if (cleanupStarted) {
            return;
          }
          cleanupStarted = true;
          removeProcessCleanupListeners();
          try {
            await Effect.runPromise(
              stopProject({
                composeFiles,
                projectDirectory,
                cwd: composeCwd,
                projectName,
              }),
            );
          } finally {
            try {
              await Effect.runPromise(removeContainer(containerName));
            } finally {
              cleanupRuntimeOverride();
            }
          }
        },
      };

      return handle;
    },
  });
};

const listInitializedRecursiveSubmodulePaths = async (
  worktreePath: string,
  timeoutMs: number,
): Promise<string[]> => {
  if (!existsSync(join(worktreePath, ".gitmodules"))) {
    return [];
  }

  // Git supplies displaypath as a path relative to the outermost worktree,
  // including for recursively nested initialized submodules.
  const output = await execGit(
    [
      "submodule",
      "foreach",
      "--recursive",
      "--quiet",
      'printf "%s\\0" "$displaypath"',
    ],
    worktreePath,
    timeoutMs,
  );
  return output.split("\0").filter(Boolean);
};

const refreshContainerGitSafeDirectories = async (
  containerName: string,
  hostWorktreePath: string,
  sandboxWorktreePath: string,
  timeoutMs: number,
): Promise<void> => {
  const initializedSubmodulePaths =
    await listInitializedRecursiveSubmodulePaths(hostWorktreePath, timeoutMs);
  await registerContainerGitSafeDirectories(
    containerName,
    sandboxWorktreePath,
    initializedSubmodulePaths,
    timeoutMs,
  );
};

const registerContainerGitSafeDirectories = async (
  containerName: string,
  sandboxWorktreePath: string,
  initializedSubmodulePaths: readonly string[],
  timeoutMs: number,
): Promise<void> => {
  const worktreeRoot = posixPath.resolve(sandboxWorktreePath);
  const lexicalDirectories = [worktreeRoot];

  for (const submodulePath of initializedSubmodulePaths) {
    const normalizedRelativePath = posixPath.relative(
      worktreeRoot,
      posixPath.resolve(worktreeRoot, submodulePath),
    );
    if (
      normalizedRelativePath === '..' ||
      normalizedRelativePath.startsWith('../') ||
      posixPath.isAbsolute(normalizedRelativePath)
    ) {
      throw new Error(
        `Initialized submodule path escapes the mounted worktree: ${submodulePath}`,
      );
    }
    lexicalDirectories.push(
      posixPath.resolve(worktreeRoot, normalizedRelativePath),
    );
  }

  for (const lexicalDirectory of new Set(lexicalDirectories)) {
    const safeDirectory = await canonicalizeContainerGitDirectory(
      containerName,
      worktreeRoot,
      lexicalDirectory,
      timeoutMs,
    );
    await registerContainerGitSafeDirectory(
      containerName,
      safeDirectory,
      timeoutMs,
    );
  }
};

const canonicalizeContainerGitDirectory = (
  containerName: string,
  worktreeRoot: string,
  candidate: string,
  timeoutMs: number,
): Promise<string> =>
  new Promise((resolve, reject) => {
    const script = [
      'set -eu',
      '# SANDCASTLE_CANONICAL_DIRECTORY',
      'root=$(CDPATH= cd "$1" && pwd -P)',
      'candidate=$(CDPATH= cd "$2" && pwd -P)',
      'case "$candidate" in',
      '  "$root"|"$root"/*) printf "%s\\0" "$candidate" ;;',
      '  *)',
      '    printf "Initialized submodule canonical container path escapes the mounted worktree: %s\\n" "$candidate" >&2',
      '    exit 64',
      '    ;;',
      'esac',
    ].join('\n');
    execFile(
      'docker',
      [
        'exec',
        containerName,
        'sh',
        '-c',
        script,
        'sandcastle-canonical-directory',
        worktreeRoot,
        candidate,
      ],
      {
        maxBuffer: 10 * 1024 * 1024,
        timeout: timeoutMs,
        encoding: 'buffer',
      },
      (error, stdout, stderr) => {
        if (error) {
          const detail = stderr?.toString().trim() || error.message;
          reject(new Error(detail));
          return;
        }
        const canonicalDirectory = stdout.toString().split('\0', 1)[0];
        if (!canonicalDirectory) {
          reject(
            new Error(
              `Container returned no canonical path for '${candidate}'.`,
            ),
          );
          return;
        }
        resolve(canonicalDirectory);
      },
    );
  });

const registerContainerGitSafeDirectory = (
  containerName: string,
  safeDirectory: string,
  timeoutMs: number,
): Promise<void> =>
  new Promise((resolve, reject) => {
    execFile(
      "docker",
      [
        "exec",
        containerName,
        "git",
        "config",
        "--global",
        "--add",
        "safe.directory",
        safeDirectory,
      ],
      {
        maxBuffer: 10 * 1024 * 1024,
        timeout: timeoutMs,
      },
      (error, _stdout, stderr) => {
        if (error) {
          const detail = stderr?.toString().trim() || error.message;
          reject(
            new Error(
              `Git safe.directory registration failed for '${safeDirectory}': ${detail}`,
            ),
          );
          return;
        }
        resolve();
      },
    );
  });

let submodulePreparationQueue: Promise<void> = Promise.resolve();

const prepareSubmodulesQueued = async (
  options: NormalizedSubmoduleOptions | undefined,
  worktreePath: string,
  hostRepoPath: string,
): Promise<void> => {
  const previous = submodulePreparationQueue;
  let releaseCurrent!: () => void;
  submodulePreparationQueue = new Promise((resolve) => {
    releaseCurrent = resolve;
  });

  await previous.catch(() => undefined);
  try {
    await prepareSubmodules(options, worktreePath, hostRepoPath);
  } finally {
    releaseCurrent();
  }
};

const prepareSubmodules = async (
  options: NormalizedSubmoduleOptions | undefined,
  worktreePath: string,
  hostRepoPath: string,
): Promise<void> => {
  if (options === undefined) {
    return;
  }
  if (
    options.mode === "auto" &&
    !existsSync(join(worktreePath, ".gitmodules"))
  ) {
    return;
  }

  if (resolvePath(worktreePath) === resolvePath(hostRepoPath)) {
    if (options.onHead === "skip") {
      return;
    }
    if (options.onHead === "error") {
      throw new Error(
        "Submodule preparation would run in head mode. " +
          "Set submodules.onHead to 'allow' to permit modifying the host checkout.",
      );
    }
  }

  const recursiveArgs = options.recursive ? ["--recursive"] : [];

  if (options.sync) {
    await execGit(
      ["submodule", "sync", ...recursiveArgs],
      worktreePath,
      options.timeoutMs,
    );
  }

  await execGit(
    [
      "submodule",
      "update",
      "--init",
      ...recursiveArgs,
      ...(options.jobs === undefined ? [] : ["--jobs", String(options.jobs)]),
    ],
    worktreePath,
    options.timeoutMs,
  );

  if (options.verify) {
    const status = await execGit(
      ["submodule", "status", ...recursiveArgs],
      worktreePath,
      options.timeoutMs,
    );
    const missingSubmodules = status
      .split(/\r?\n/)
      .map((line) => line.trimEnd())
      .filter((line) => line.startsWith("-"));
    if (missingSubmodules.length > 0) {
      throw new Error(
        `Submodule verification failed; uninitialized submodules:\n${missingSubmodules.join("\n")}`,
      );
    }
  }
};

const normalizeSubmoduleOptions = (
  options: DockerComposeSubmoduleOptions | undefined,
): NormalizedSubmoduleOptions | undefined => {
  if (options === undefined) {
    return undefined;
  }
  if (options === "recursive") {
    return {
      mode: "auto",
      recursive: true,
      sync: true,
      jobs: 4,
      timeoutMs: DEFAULT_SUBMODULE_TIMEOUT_MS,
      verify: true,
      onHead: "allow",
    };
  }

  const mode = options.mode ?? "auto";
  if (mode !== "auto" && mode !== "always") {
    throw new Error(`Unsupported submodule mode: ${String(mode)}`);
  }
  const onHead = options.onHead ?? "error";
  if (onHead !== "allow" && onHead !== "skip" && onHead !== "error") {
    throw new Error(`Unsupported submodule onHead value: ${String(onHead)}`);
  }
  const timeoutMs = options.timeoutMs ?? DEFAULT_SUBMODULE_TIMEOUT_MS;
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1) {
    throw new Error("submodules.timeoutMs must be a positive integer.");
  }
  if (
    options.jobs !== undefined &&
    (!Number.isInteger(options.jobs) || options.jobs < 1)
  ) {
    throw new Error("submodules.jobs must be a positive integer.");
  }

  return {
    mode,
    recursive: options.recursive ?? false,
    sync: options.sync ?? false,
    ...(options.jobs === undefined ? {} : { jobs: options.jobs }),
    timeoutMs,
    verify: options.verify ?? false,
    onHead,
  };
};

const execGit = (
  args: readonly string[],
  cwd: string,
  timeoutMs: number,
): Promise<string> =>
  new Promise((resolve, reject) => {
    execFile(
      "git",
      [...args],
      {
        cwd,
        env: {
          ...process.env,
          GIT_NO_REPLACE_OBJECTS: "1",
          GIT_TERMINAL_PROMPT: "0",
        },
        maxBuffer: 10 * 1024 * 1024,
        timeout: timeoutMs,
      },
      (error, stdout, stderr) => {
        if (error) {
          const command = `git ${args.join(" ")}`;
          const detail = stderr?.toString().trim() || error.message;
          reject(new Error(`${command} failed: ${detail}`));
          return;
        }
        resolve(stdout.toString());
      },
    );
  });

const effectiveWorktreeMountServices = (
  services: readonly string[],
  serviceName: string,
): string[] => {
  const ignoredServices = new Set([DEFAULT_SERVICE_NAME, serviceName]);
  return [
    ...new Set(services.filter((service) => !ignoredServices.has(service))),
  ];
};

const createRuntimeOverride = (
  serviceName: string,
  groups: readonly (string | number)[],
  worktreeMount: {
    readonly services: readonly string[];
    readonly hostWorktreePath: string;
    readonly sandboxWorktreePath: string;
  },
): { readonly composeFile: string; readonly cleanup: () => void } | undefined => {
  if (groups.length === 0 && worktreeMount.services.length === 0) {
    return undefined;
  }

  const overrideDirectory = mkdtempSync(
    join(tmpdir(), "sandcastle-compose-"),
  );
  const composeFile = join(overrideDirectory, "runtime.override.yaml");
  writeFileSync(
    composeFile,
    renderRuntimeOverride(serviceName, groups, worktreeMount),
    "utf8",
  );

  return {
    composeFile,
    cleanup: () => rmSync(overrideDirectory, { recursive: true, force: true }),
  };
};

const composeDownArgs = (options: {
  readonly composeFiles: readonly string[];
  readonly projectDirectory: string;
  readonly projectName: string;
}): string[] => {
  const args = ["compose"];
  for (const composeFile of options.composeFiles) {
    args.push("-f", composeFile);
  }
  args.push(
    "--project-directory",
    options.projectDirectory,
    "-p",
    options.projectName,
    "down",
    "--remove-orphans",
  );
  return args;
};

const renderRuntimeOverride = (
  serviceName: string,
  groups: readonly (string | number)[],
  worktreeMount: {
    readonly services: readonly string[];
    readonly hostWorktreePath: string;
    readonly sandboxWorktreePath: string;
  },
): string => {
  const lines = ["services:"];
  if (groups.length > 0) {
    lines.push(
      `  ${JSON.stringify(serviceName)}:`,
      "    group_add:",
      ...groups.map((group) => `      - ${JSON.stringify(String(group))}`),
    );
  }
  for (const service of worktreeMount.services) {
    lines.push(
      `  ${JSON.stringify(service)}:`,
      "    volumes:",
      "      - type: bind",
      `        source: ${JSON.stringify(worktreeMount.hostWorktreePath)}`,
      `        target: ${JSON.stringify(worktreeMount.sandboxWorktreePath)}`,
    );
  }
  return `${lines.join("\n")}\n`;
};
