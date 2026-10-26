import {spawnSync, type SpawnSyncOptionsWithStringEncoding} from 'node:child_process';

export const DEFAULT_GIT_TIMEOUT_MS = 300_000;
const PROCESS_GROUP_GRACE_MS = 1_000;
const MAX_GIT_OUTPUT_BYTES = 10 * 1024 * 1024;
const GITHUB_HTTPS_CREDENTIAL_ARGS = [
  '-c',
  'credential.https://github.com.helper=',
  '-c',
  'credential.https://github.com.helper=!gh auth git-credential',
] as const;

const BOUNDED_GIT_RUNNER = String.raw`
const {spawn} = require("node:child_process");
const cwd = process.argv[1];
const timeoutMs = Number(process.argv[2]);
const maxOutputBytes = Number(process.argv[3]);
const graceMs = Number(process.argv[4]);
const args = process.argv.slice(5);
const child = spawn("git", args, {
  cwd,
  detached: process.platform !== "win32",
  env: process.env,
  stdio: ["ignore", "pipe", "pipe"],
  windowsHide: true,
});
const stdout = [];
const stderr = [];
let stdoutBytes = 0;
let stderrBytes = 0;
let timedOut = false;
let outputExceeded = false;
let escalation;

const terminate = (signal) => {
  try {
    if (process.platform === "win32") {
      child.kill(signal);
    } else if (child.pid !== undefined) {
      process.kill(-child.pid, signal);
    }
  } catch {}
};
const retain = (chunks, chunk, stream) => {
  if (stream === "stdout") stdoutBytes += chunk.length;
  else stderrBytes += chunk.length;
  if (stdoutBytes + stderrBytes <= maxOutputBytes) {
    chunks.push(chunk);
    return;
  }
  if (!outputExceeded) {
    outputExceeded = true;
    terminate("SIGKILL");
  }
};
child.stdout.on("data", (chunk) => retain(stdout, chunk, "stdout"));
child.stderr.on("data", (chunk) => retain(stderr, chunk, "stderr"));
const deadline = setTimeout(() => {
  timedOut = true;
  terminate("SIGTERM");
  escalation = setTimeout(() => terminate("SIGKILL"), graceMs);
}, timeoutMs);

child.once("error", (error) => {
  clearTimeout(deadline);
  if (escalation !== undefined) clearTimeout(escalation);
  process.stderr.write(error.message + "\n");
  process.exit(127);
});
child.once("close", (code, signal) => {
  clearTimeout(deadline);
  if (escalation !== undefined) clearTimeout(escalation);
  if (timedOut || outputExceeded) terminate("SIGKILL");
  if (stdout.length > 0) process.stdout.write(Buffer.concat(stdout));
  if (stderr.length > 0) process.stderr.write(Buffer.concat(stderr));
  if (timedOut) {
    process.stderr.write("\nSANDCASTLE_GIT_DEADLINE_EXCEEDED\n");
    process.exit(124);
  }
  if (outputExceeded) {
    process.stderr.write("\nSANDCASTLE_GIT_OUTPUT_LIMIT_EXCEEDED\n");
    process.exit(125);
  }
  process.exitCode = code ?? (signal === null ? 1 : 128);
});
`;

export interface GitProcessOptions {
  readonly stdio?: 'pipe' | 'inherit';
  readonly timeoutMs?: number;
  readonly allowExitCodes?: readonly number[];
}

export interface GitProcessResult {
  readonly stdout: string;
  readonly stderr: string;
  readonly status: number;
}

function renderedCommand(args: readonly string[]): string {
  return ['git', ...args].map((part) => JSON.stringify(part)).join(' ');
}

export function configuredGitTimeoutMs(explicit: number | undefined): number {
  if (explicit !== undefined) return explicit;
  const configured = process.env.SANDCASTLE_GIT_TIMEOUT_MS;
  if (configured === undefined || configured.trim() === '') {
    return DEFAULT_GIT_TIMEOUT_MS;
  }
  return Number(configured);
}

/**
 * Runs one bounded Git process with replacement refs and prompts disabled.
 *
 * Every caller receives the command, working directory, and deadline in an
 * error so a retained Sandcastle run remains diagnosable.
 */
export function runGitProcess(
  cwd: string,
  args: readonly string[],
  options: GitProcessOptions = {},
): GitProcessResult {
  const timeoutMs = configuredGitTimeoutMs(options.timeoutMs);
  if (!Number.isSafeInteger(timeoutMs) || timeoutMs <= 0) {
    throw new Error(`Git timeout must be a positive integer; received ${timeoutMs}.`);
  }
  // Clear inherited GitHub helpers before delegating credentials to the
  // already-required GitHub CLI without placing its token in process arguments.
  const processArgs = [...GITHUB_HTTPS_CREDENTIAL_ARGS, ...args];
  const stdio = options.stdio ?? 'pipe';
  const spawnOptions: SpawnSyncOptionsWithStringEncoding = {
    encoding: 'utf8',
    stdio,
    timeout: timeoutMs + PROCESS_GROUP_GRACE_MS + 5_000,
    killSignal: 'SIGKILL',
    maxBuffer: MAX_GIT_OUTPUT_BYTES + 1024 * 1024,
    env: {
      ...process.env,
      GIT_NO_REPLACE_OBJECTS: '1',
      GIT_TERMINAL_PROMPT: '0',
    },
  };
  const result = spawnSync(
    process.execPath,
    [
      '-e',
      BOUNDED_GIT_RUNNER,
      cwd,
      String(timeoutMs),
      String(MAX_GIT_OUTPUT_BYTES),
      String(PROCESS_GROUP_GRACE_MS),
      ...processArgs,
    ],
    spawnOptions,
  );
  const command = renderedCommand(processArgs);
  if (result.error !== undefined) {
    const code = (result.error as NodeJS.ErrnoException).code;
    const reason =
      code === 'ETIMEDOUT'
        ? `exceeded its ${timeoutMs}ms deadline and was terminated`
        : `could not start: ${result.error.message}`;
    throw new Error(`Git command ${reason} in ${cwd}: ${command}`, {
      cause: result.error,
    });
  }
  if (result.signal !== null) {
    throw new Error(
      `Git command was terminated by ${result.signal} in ${cwd}: ${command}`,
    );
  }
  const status = result.status ?? 1;
  if (status === 124) {
    throw new Error(
      `Git command exceeded its ${timeoutMs}ms deadline and was terminated in ${cwd}: ${command}`,
    );
  }
  if (status === 125) {
    throw new Error(
      `Git command exceeded its ${MAX_GIT_OUTPUT_BYTES}-byte output limit in ${cwd}: ${command}`,
    );
  }
  const allowed = new Set(options.allowExitCodes ?? [0]);
  if (!allowed.has(status)) {
    const stderr = (result.stderr ?? '').trim();
    throw new Error(
      `Git command failed with exit ${status} in ${cwd}: ${command}` +
        (stderr === '' ? '' : `\n${stderr}`),
    );
  }
  return {
    stdout: (result.stdout ?? '').trim(),
    stderr: (result.stderr ?? '').trim(),
    status,
  };
}

export function gitOutput(
  cwd: string,
  args: readonly string[],
  options: GitProcessOptions = {},
): string {
  return runGitProcess(cwd, args, options).stdout;
}
