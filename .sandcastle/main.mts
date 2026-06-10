/**
 * @fileoverview Entry point for running the Sandcastle agent loop against the
 * llm-hanabi repository.
 *
 * Sandcastle launches a Codex coding agent inside a Docker sandbox, points it
 * at a prompt file, and lets it iterate on the repository. This script performs
 * the host-side setup that an agent run needs before delegating to `run()`:
 *
 *   1. Ensures the Docker sandbox image exists (building it on demand).
 *   2. Resolves a GitHub token so the agent can interact with the repo.
 *   3. Parses the command-line flags that select the run mode and iteration
 *      count.
 *
 * Usage:
 *
 *   Normal implementation-review mode:
 *     npm run sandcastle
 *
 *   Normal implementation-review mode with live stdout logging:
 *     npm run sandcastle -- --stdout
 *
 *   Smoke-test mode, default 1 iteration:
 *     npm run sandcastle -- --smoke
 *
 *   Smoke-test mode with N iterations:
 *     npm run sandcastle -- --smoke --iterations 3
 *
 *   Smoke-test mode with live stdout logging:
 *     npm run sandcastle -- --smoke --stdout
 *
 *   Normal implementation-review mode with N iterations:
 *     npm run sandcastle -- --iterations 5
 *
 * Normal mode commits one implementation slice locally, merges it back to the
 * current host branch, then stops so a separate review/fix loop can inspect a
 * stable committed diff. Smoke mode remains isolated in Sandcastle's temporary
 * worktree.
 *
 * Codex auth is expected to already be prepared on the host at:
 *   ~/.codex-shared/auth.json
 *   ~/.codex-shared/config.toml
 */

import {execFileSync} from 'node:child_process';

import {codex, run} from '@ai-hero/sandcastle';
import {docker} from '@ai-hero/sandcastle/sandboxes/docker';
import {
  Command,
  CommanderError,
  InvalidArgumentError,
} from '@commander-js/extra-typings';

/** Name (and tag) of the Docker image used for the agent sandbox. */
const DOCKER_IMAGE_NAME = 'sandcastle:llm-hanabi';

/** Iteration count used when `--iterations` is not supplied. */
const DEFAULT_ITERATIONS = 1;

/**
 * Shell command run inside the sandbox once it becomes ready.
 *
 * It populates the agent's Codex home (`/home/agent/.codex`) from the read-only
 * host mount (`/home/agent/.codex-host`): it copies the auth/config files (when
 * present), fixes ownership and permissions for the `agent` user, and finally
 * asserts that the required `auth.json` and `config.toml` exist and are
 * non-empty so the run fails fast on a broken credential mount.
 */
const PREPARE_CODEX_HOME_COMMAND =
  'set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e "/home/agent/.codex-host/$item" ]; then cp -R "/home/agent/.codex-host/$item" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml';

/** Installs Node dependencies inside the sandbox (skipped in smoke mode). */
const INSTALL_NODE_DEPENDENCIES_COMMAND = 'npm ci';

/** Installs Python dependencies inside the sandbox (skipped in smoke mode). */
const INSTALL_PYTHON_DEPENDENCIES_COMMAND = 'uv sync --locked';

/** npm can be slow after a fresh Docker image rebuild. */
const INSTALL_NODE_DEPENDENCIES_TIMEOUT_MS = 180_000;

/** uv may need to build or verify a fresh Linux virtualenv in Docker. */
const INSTALL_PYTHON_DEPENDENCIES_TIMEOUT_MS = 300_000;

/** Parsed command-line options that configure a run. */
export interface CliOptions {
  /** Run the lightweight smoke-test loop instead of the real worker. */
  readonly smoke: boolean;
  /** Stream sandbox logs live to stdout. */
  readonly stdout: boolean;
  /** Maximum number of agent iterations to run. */
  readonly iterations: number;
}

/**
 * Commander argument parser for `--iterations`. Validates that the value is a
 * positive integer.
 *
 * @param value The raw flag value as typed on the command line.
 * @return The parsed iteration count.
 * @throws InvalidArgumentError If the value is not a positive integer, so
 *     Commander reports it as a usage error.
 */
function parseIterations(value: string): number {
  const iterations = Number.parseInt(value, 10);
  if (!Number.isFinite(iterations) || iterations < 1) {
    throw new InvalidArgumentError('Expected a positive integer.');
  }
  return iterations;
}

/**
 * Parses the command-line arguments into typed {@link CliOptions}.
 *
 * @param args The user arguments (i.e. `process.argv` without the leading node
 *     and script entries).
 * @return The parsed options, with defaults applied for any absent flags.
 * @throws CommanderError On invalid input (e.g. a bad `--iterations` value or
 *     an unknown option); the error message is written to stderr first.
 */
export function parseCliOptions(args: readonly string[]): CliOptions {
  const program = new Command()
    .name('sandcastle')
    .description('Configure and launch a Sandcastle agent run.')
    .option(
      '--smoke',
      'Run the lightweight smoke-test loop instead of the real worker.',
      false,
    )
    .option('--stdout', 'Stream sandbox logs live to stdout.', false)
    .option(
      '--iterations <count>',
      'Maximum number of agent iterations to run.',
      parseIterations,
      DEFAULT_ITERATIONS,
    )
    // Throw a CommanderError instead of calling process.exit, so callers (and
    // tests) can observe and handle parse failures.
    .exitOverride()
    .parse([...args], {from: 'user'});

  return program.opts();
}

/**
 * Ensures the Docker sandbox image exists locally, building it on demand.
 *
 * The build is delegated to the Sandcastle CLI so the image is produced exactly
 * the way Sandcastle expects.
 */
function ensureDockerImageBuilt(): void {
  try {
    // `docker image inspect` exits non-zero when the image is absent. We
    // suppress all of its output and only care whether the command succeeds.
    execFileSync(
      'docker',
      ['image', 'inspect', DOCKER_IMAGE_NAME, '--format', '{{.Id}}'],
      {stdio: ['ignore', 'ignore', 'ignore']},
    );
    return;
  } catch {
    console.log(
      `Docker image ${DOCKER_IMAGE_NAME} is missing; building it now...`,
    );

    // Build through the Sandcastle CLI, inheriting stdio so build progress is
    // visible to the user.
    execFileSync(
      'npx',
      [
        'sandcastle',
        'docker',
        'build-image',
        '--image-name',
        DOCKER_IMAGE_NAME,
      ],
      {stdio: 'inherit'},
    );
  }
}

/**
 * Resolves a GitHub token for the agent to use.
 *
 * Prefers the `GH_TOKEN` environment variable and falls back to the token from
 * the authenticated `gh` CLI.
 *
 * @return A non-empty GitHub token.
 * @throws Error If no token can be obtained from either source.
 */
function resolveGitHubToken(): string {
  const tokenFromEnv = process.env.GH_TOKEN?.trim();
  if (tokenFromEnv) {
    return tokenFromEnv;
  }

  try {
    // `gh auth token` prints the active token. Capture stdout and forward
    // stderr so any auth errors surface directly to the user.
    return execFileSync('gh', ['auth', 'token'], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
    }).trim();
  } catch {
    throw new Error(
      'Could not get a GitHub token. Run `gh auth login`, or set GH_TOKEN before running Sandcastle.',
    );
  }
}

/**
 * Configures and launches a Sandcastle agent run.
 *
 * Prepares the host (builds the sandbox image if needed, resolves a GitHub
 * token), then hands a fully-assembled options object to Sandcastle's `run()`.
 */
async function main(): Promise<void> {
  // Parse the command line first so invalid flags fail before any host work.
  const {smoke, stdout, iterations} = parseCliOptions(process.argv.slice(2));

  // Prepare the host before starting the run. Order matters: build the image
  // first, then resolve credentials.
  ensureDockerImageBuilt();
  const githubToken = resolveGitHubToken();

  // Assemble every multi-line value passed to run() up front, so the run() call
  // itself reads as a flat list of settings. Short values stay inline below.

  // Distinct names keep smoke runs and real worker runs separable in logs.
  const name = smoke ? 'smoke' : 'worker';

  // The agent executes inside a Docker sandbox built from DOCKER_IMAGE_NAME.
  const sandbox = docker({
    imageName: DOCKER_IMAGE_NAME,
    // Expose the resolved GitHub token to the agent as GH_TOKEN.
    env: {GH_TOKEN: githubToken},
    mounts: [
      {
        // Mount the host's shared Codex auth/config read-only. The
        // onSandboxReady hook copies it into the agent's writable Codex home.
        hostPath: '~/.codex-shared',
        sandboxPath: '/home/agent/.codex-host',
        readonly: true,
      },
      {
        // Mount user-managed skills at $HOME/.agents/skills, which Codex
        // scans automatically for user-scoped skills.
        hostPath: '~/.agents',
        sandboxPath: '/home/agent/.agents',
        readonly: true,
      },
      {
        // The ~/.agents/skills entries are symlinks into ~/.skills, so both
        // trees must be present in the sandbox for the links to resolve.
        hostPath: '~/.skills',
        sandboxPath: '/Users/ravi/.skills',
        readonly: true,
      },
    ],
  });

  // Codex agent configuration.
  const agent = codex('gpt-5.5', {
    effort: 'medium',
    env: {CODEX_HOME: '/home/agent/.codex'},
  });

  // Smoke mode uses a lightweight prompt; normal mode uses the full prompt.
  const promptFile = smoke
    ? './.sandcastle/prompt.smoke.md'
    : './.sandcastle/prompt.md';

  // Normal mode commits in a temporary worktree and merges those commits back
  // to the current host branch, giving the reviewer a stable committed diff.
  // Smoke mode starts from an empty temporary worktree.
  const copyToWorktree = smoke ? [] : ['node_modules'];

  // Normal mode stops as soon as one issue is ready for review. Smoke mode
  // deliberately uses a signal the prompt will not print, so --iterations N
  // actually runs N smoke iterations.
  const completionSignal = smoke
    ? '__SANDCASTLE_SMOKE_DO_NOT_STOP__'
    : 'COMPLETE';

  // Commands run inside the sandbox once it is ready, before iterations begin.
  // The dependency install is skipped in smoke mode to keep it fast.
  const onSandboxReady = [
    {command: PREPARE_CODEX_HOME_COMMAND},
    ...(smoke
      ? []
      : [
          {
            command: INSTALL_NODE_DEPENDENCIES_COMMAND,
            timeoutMs: INSTALL_NODE_DEPENDENCIES_TIMEOUT_MS,
          },
          {
            command: INSTALL_PYTHON_DEPENDENCIES_COMMAND,
            timeoutMs: INSTALL_PYTHON_DEPENDENCIES_TIMEOUT_MS,
          },
        ]),
  ];
  const hooks = {sandbox: {onSandboxReady}};

  await run({
    name,
    sandbox,
    agent,
    promptFile,
    maxIterations: iterations,
    branchStrategy: {type: 'merge-to-head'},
    copyToWorktree,
    completionSignal,
    // Stream logs to stdout only when explicitly requested via --stdout.
    logging: stdout ? {type: 'stdout'} : undefined,
    hooks,
  });
}

// Run only when executed directly (e.g. `tsx main.mts`), not when imported by
// tests. `import.meta.main` is true only for the program's entry module.
if (import.meta.main) {
  try {
    await main();
  } catch (error) {
    // Commander throws on `--help`, `--version`, or bad input (it has already
    // written any usage/error text). Exit with its code instead of surfacing
    // an unhandled rejection; re-throw anything else.
    if (error instanceof CommanderError) {
      process.exit(error.exitCode);
    }
    throw error;
  }
}
