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
 *   Normal implementation-review mode for a specific issue:
 *     npm run sandcastle -- --issue 37
 *
 *   Plan only from issues whose parent is a given PRD:
 *     npm run sandcastle -- --prd 50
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
import {readFileSync} from 'node:fs';

import {codex, run, type RunOptions} from '@ai-hero/sandcastle';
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

/** Completion signal the implement/review/edit prompts emit when finished. */
const NORMAL_COMPLETION_SIGNAL = 'COMPLETE';

/**
 * Smoke mode deliberately uses a signal the prompt never prints, so
 * `--iterations N` actually runs N smoke iterations.
 */
const SMOKE_COMPLETION_SIGNAL = '__SANDCASTLE_SMOKE_DO_NOT_STOP__';

/** Prompt files for each pipeline phase. */
const PLAN_PROMPT_FILE = './.sandcastle/plan-prompt.md';
const IMPLEMENT_PROMPT_FILE = './.sandcastle/implement-prompt.md';
const REVIEW_PROMPT_FILE = './.sandcastle/review-prompt.md';
export const REVIEW_EDIT_PROMPT_FILE = './.sandcastle/review-edit-prompt.md';

/**
 * Relay headroom for the implement phase. The same prompt is re-run with a
 * fresh context window (sharing the worktree) until the agent emits the
 * completion signal, so a large issue that does not finish in one pass can
 * continue from its own committed progress. Plan/review are one-shot.
 */
const IMPLEMENT_MAX_ITERATIONS = 5;

/** Parsed command-line options that configure a run. */
export interface CliOptions {
  /** Run the lightweight smoke-test loop instead of the real worker. */
  readonly smoke: boolean;
  /** Stream sandbox logs live to stdout. */
  readonly stdout: boolean;
  /** Maximum number of agent iterations to run. */
  readonly iterations: number;
  /** Specific GitHub issue number to run, bypassing planner selection. */
  readonly issue?: number;
  /**
   * PRD/parent issue number. When set, the planner only considers issues whose
   * `## Parent` section points at this issue. Ignored when `issue` is set
   * (a forced issue bypasses the planner entirely).
   */
  readonly prd?: number;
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
 * Commander argument parser for `--issue`. Validates that the value is a
 * positive integer GitHub issue number.
 *
 * @param value The raw flag value as typed on the command line.
 * @return The parsed issue number.
 * @throws InvalidArgumentError If the value is not a positive integer.
 */
function parseIssue(value: string): number {
  const issue = Number.parseInt(value, 10);
  if (!Number.isFinite(issue) || issue < 1) {
    throw new InvalidArgumentError('Expected a positive integer.');
  }
  return issue;
}

/**
 * Commander argument parser for `--prd`. Validates that the value is a positive
 * integer GitHub issue number identifying a PRD/parent issue.
 *
 * @param value The raw flag value as typed on the command line.
 * @return The parsed PRD issue number.
 * @throws InvalidArgumentError If the value is not a positive integer.
 */
function parsePrd(value: string): number {
  const prd = Number.parseInt(value, 10);
  if (!Number.isFinite(prd) || prd < 1) {
    throw new InvalidArgumentError('Expected a positive integer.');
  }
  return prd;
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
    .option(
      '--issue <number>',
      'Run one specific GitHub issue and bypass planner selection.',
      parseIssue,
    )
    .option(
      '--prd <number>',
      'Restrict planner selection to issues whose parent is this PRD issue.',
      parsePrd,
    )
    // Throw a CommanderError instead of calling process.exit, so callers (and
    // tests) can observe and handle parse failures.
    .exitOverride()
    .parse([...args], {from: 'user'});

  return program.opts();
}

/** A single issue selected by the planner phase. */
export interface PickedIssue {
  /** GitHub issue number to work on. */
  readonly number: number;
  /** Issue title (best-effort; defaults to empty when absent). */
  readonly title: string;
}

/** An open, agent-ready issue fetched from GitHub as a planner candidate. */
export interface ReadyIssue {
  /** GitHub issue number. */
  readonly number: number;
  /** Issue title. */
  readonly title: string;
  /** Issue body (Markdown); the parent reference is read from this. */
  readonly body: string;
}

/**
 * Extracts the parent issue number from an issue body.
 *
 * Issues authored by the PRD/issues workflow carry a `## Parent` section whose
 * first issue reference (e.g. `#50`) names the parent PRD. This reads that
 * reference and ignores `#`-references in other sections (such as `## Blocked
 * by`), so a slice that lists sibling blockers is not mistaken for a child of
 * those siblings.
 *
 * @param body The issue body Markdown.
 * @return The parent issue number, or `undefined` when there is no `## Parent`
 *     section with an issue reference.
 */
export function extractParentIssue(body: string): number | undefined {
  let inParentSection = false;
  for (const line of body.split(/\r?\n/)) {
    const heading = line.match(/^\s{0,3}#{1,6}\s+(.*\S)\s*$/);
    if (heading) {
      // A new heading ends the Parent section and may begin it.
      inParentSection = /^parent$/i.test(heading[1].trim());
      continue;
    }
    if (inParentSection) {
      const reference = line.match(/#(\d+)/);
      if (reference) {
        return Number.parseInt(reference[1], 10);
      }
    }
  }
  return undefined;
}

/**
 * Keeps only the issues whose parent is the given PRD issue number.
 *
 * @param issues Candidate issues.
 * @param prd The PRD/parent issue number to match.
 * @return The subset of `issues` whose `## Parent` points at `prd`.
 */
export function filterByParent(
  issues: readonly ReadyIssue[],
  prd: number,
): ReadyIssue[] {
  return issues.filter((issue) => extractParentIssue(issue.body) === prd);
}

/**
 * Renders the eligible issues as a compact bullet list for the planner prompt.
 *
 * Only number and title are shown; the planner opens each issue itself to read
 * the full body and dependency relationships.
 *
 * @param issues The eligible issues.
 * @return A Markdown bullet list, or `(none)` when empty.
 */
export function formatEligibleIssues(issues: readonly ReadyIssue[]): string {
  if (issues.length === 0) {
    return '(none)';
  }
  return issues.map((issue) => `- #${issue.number} — ${issue.title}`).join('\n');
}

/**
 * Fetches the open, agent-ready issues from GitHub on the host.
 *
 * @return The open issues labelled `ready-for-agent` (number, title, body).
 */
function fetchReadyIssues(): ReadyIssue[] {
  const stdout = execFileSync(
    'gh',
    [
      'issue',
      'list',
      '--state',
      'open',
      '--label',
      'ready-for-agent',
      '--limit',
      '100',
      '--json',
      'number,title,body',
    ],
    {encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit']},
  );
  return JSON.parse(stdout) as ReadyIssue[];
}

/**
 * Extracts the planner's chosen issue from its stdout.
 *
 * The planner emits a single `<plan>{"number": N, "title": "..."}</plan>` block.
 * Anything else (missing block, malformed JSON, or a payload without a numeric
 * `number`) is treated as "no issue selected".
 *
 * @param stdout Raw stdout from the planner agent run.
 * @return The picked issue, or `undefined` when no valid plan was emitted.
 */
export function parsePlan(stdout: string): PickedIssue | undefined {
  const match = stdout.match(/<plan>([\s\S]*?)<\/plan>/);
  if (!match) {
    return undefined;
  }

  let payload: unknown;
  try {
    payload = JSON.parse(match[1]);
  } catch {
    return undefined;
  }

  if (
    typeof payload !== 'object' ||
    payload === null ||
    typeof (payload as {number?: unknown}).number !== 'number'
  ) {
    return undefined;
  }

  const {number, title} = payload as {number: number; title?: unknown};
  return {number, title: typeof title === 'string' ? title : ''};
}

/**
 * Ensures the Docker sandbox image exists locally, building it on demand.
 *
 * The build is delegated to the Sandcastle CLI so the image is produced exactly
 * the way Sandcastle expects.
 */
export function ensureDockerImageBuilt(): void {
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
export function resolveGitHubToken(): string {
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
 * Builds the Docker sandbox provider shared by every phase.
 *
 * @param githubToken Token exposed to the agent as `GH_TOKEN`.
 */
export function buildSandbox(githubToken: string) {
  return docker({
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
}

/** A Codex model plus reasoning effort, named so phases can pick deliberately. */
export interface AgentSpec {
  /** Codex model id (e.g. `gpt-5.4`). */
  readonly model: string;
  /** Reasoning effort level. */
  readonly effort: 'low' | 'medium' | 'high' | 'xhigh';
}

/** Planning is lightweight analysis — a smaller, cheaper model is enough. */
export const PLANNER_AGENT: AgentSpec = {model: 'gpt-5.4', effort: 'medium'};

/** Implement/review/edit do the real engineering work. */
export const WORKER_AGENT: AgentSpec = {model: 'gpt-5.5', effort: 'medium'};

/**
 * Builds a Codex agent from a {@link AgentSpec}.
 *
 * @param spec Model and effort to run.
 */
export function buildAgent(spec: AgentSpec) {
  return codex(spec.model, {
    effort: spec.effort,
    env: {CODEX_HOME: '/home/agent/.codex'},
  });
}

/**
 * Builds the sandbox-ready hooks.
 *
 * @param installDeps When true, install Node and Python dependencies after the
 *     Codex home is prepared. The planner phase skips this (analysis only);
 *     implement/review need the project environment. With branch-strategy
 *     worktree reuse the install is a fast verify on later phases.
 */
export function buildHooks(installDeps: boolean) {
  const onSandboxReady = [
    {command: PREPARE_CODEX_HOME_COMMAND},
    ...(installDeps
      ? [
          {
            command: INSTALL_NODE_DEPENDENCIES_COMMAND,
            timeoutMs: INSTALL_NODE_DEPENDENCIES_TIMEOUT_MS,
          },
          {
            command: INSTALL_PYTHON_DEPENDENCIES_COMMAND,
            timeoutMs: INSTALL_PYTHON_DEPENDENCIES_TIMEOUT_MS,
          },
        ]
      : []),
  ];
  return {sandbox: {onSandboxReady}};
}

/** Dependencies for {@link runPipeline}; seams are injected in tests. */
export interface PipelineDeps {
  /** GitHub token exposed to every phase's sandbox. */
  readonly githubToken: string;
  /** Host branch the issue branch is cut from and merged back into. */
  readonly baseBranch: string;
  /** Logging mode forwarded to each run. */
  readonly logging?: RunOptions['logging'];
  /** Agent runner (defaults to the real Sandcastle `run`). */
  readonly run?: typeof run;
  /** Host command runner for git/gh finalization (defaults to execFileSync). */
  readonly exec?: (command: string, args: readonly string[]) => void;
  /** Reads the review-edit prompt text (defaults to reading the prompt file). */
  readonly readEditPrompt?: () => string;
  /** Builds an agent from a spec (defaults to the real Codex factory). */
  readonly makeAgent?: (spec: AgentSpec) => ReturnType<typeof buildAgent>;
  /** Specific issue to run, bypassing the planner phase. */
  readonly forcedIssue?: PickedIssue;
  /**
   * PRD/parent issue number. When set, the planner's candidate set is narrowed
   * to issues whose `## Parent` points at this PRD.
   */
  readonly prd?: number;
  /** Fetches agent-ready issues (defaults to a host `gh issue list`). */
  readonly fetchIssues?: () => ReadyIssue[];
  /**
   * Reports whether `branch` already has commits ahead of `baseBranch`
   * (defaults to a host `git rev-list --count`). Lets the gate distinguish a
   * re-run over already-implemented work from an issue with nothing on it.
   */
  readonly branchAheadOfBase?: (branch: string, baseBranch: string) => boolean;
}

/**
 * Runs one issue end-to-end: plan → implement → review → resume-edit → merge.
 *
 * All work phases share one deterministic branch (`sandcastle/issue-N`) so the
 * reviewer and editor reuse the implementer's worktree. The edit phase resumes
 * the review session, so it carries the full review context. The host merges
 * and closes only after every phase completes.
 *
 * @param deps Runtime dependencies and injectable seams.
 * @return `true` if an issue was selected and processed, `false` if the planner
 *     found nothing to do (signal for the outer loop to stop).
 */
export async function runPipeline(deps: PipelineDeps): Promise<boolean> {
  const runFn = deps.run ?? run;
  const exec =
    deps.exec ??
    ((command: string, args: readonly string[]) =>
      execFileSync(command, [...args], {stdio: 'inherit'}));
  const readEditPrompt =
    deps.readEditPrompt ?? (() => readFileSync(REVIEW_EDIT_PROMPT_FILE, 'utf8'));
  const makeAgent = deps.makeAgent ?? buildAgent;
  const branchAheadOfBase =
    deps.branchAheadOfBase ??
    ((branch: string, baseBranch: string) => {
      const count = execFileSync(
        'git',
        ['rev-list', '--count', `${baseBranch}..${branch}`],
        {encoding: 'utf8'},
      ).trim();
      return Number.parseInt(count, 10) > 0;
    });

  const sandbox = buildSandbox(deps.githubToken);
  const workerAgent = makeAgent(WORKER_AGENT);
  const lightHooks = buildHooks(false);
  const fullHooks = buildHooks(true);
  const {logging} = deps;

  // ── 1. PLAN — pick one unblocked issue (analysis only, no deps installed) ──
  let picked = deps.forcedIssue;
  if (!picked) {
    // Resolve the candidate set on the host so eligibility is a hard guarantee:
    // fetch agent-ready issues, then narrow to children of the PRD when given.
    const fetchIssues = deps.fetchIssues ?? fetchReadyIssues;
    const readyIssues = fetchIssues();
    const eligibleIssues =
      deps.prd === undefined
        ? readyIssues
        : filterByParent(readyIssues, deps.prd);

    if (eligibleIssues.length === 0) {
      console.log(
        deps.prd === undefined
          ? 'No agent-ready issues; stopping.'
          : `No agent-ready issues with parent PRD #${deps.prd}; stopping.`,
      );
      return false;
    }

    const plannerAgent = makeAgent(PLANNER_AGENT);
    const plan = await runFn({
      name: 'planner',
      sandbox,
      agent: plannerAgent,
      hooks: lightHooks,
      promptFile: PLAN_PROMPT_FILE,
      promptArgs: {
        PRD_CONTEXT:
          deps.prd === undefined
            ? ''
            : `These candidates are the implementation children of PRD #${deps.prd}.`,
        ELIGIBLE_ISSUES: formatEligibleIssues(eligibleIssues),
      },
      maxIterations: 1,
      completionSignal: NORMAL_COMPLETION_SIGNAL,
      logging,
    });
    picked = parsePlan(plan.stdout);
  }
  if (!picked) {
    console.log('Planner selected no unblocked issue; stopping.');
    return false;
  }

  console.log(`Selected issue #${picked.number}: ${picked.title}`);
  const branch = `sandcastle/issue-${picked.number}`;
  const branchStrategy = {type: 'branch', branch} as const;
  const promptArgs = {
    ISSUE_NUMBER: String(picked.number),
    ISSUE_TITLE: picked.title,
    BRANCH: branch,
    BASE_BRANCH: deps.baseBranch,
  };

  // ── 2. IMPLEMENT — creates/reuses the sandcastle/issue-N worktree ──
  const impl = await runFn({
    name: 'implement',
    sandbox,
    agent: workerAgent,
    hooks: fullHooks,
    promptArgs,
    promptFile: IMPLEMENT_PROMPT_FILE,
    branchStrategy,
    maxIterations: IMPLEMENT_MAX_ITERATIONS,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging,
  });

  // ── 3. GATE — proceed when this run committed, or when the branch already
  // holds commits ahead of base (a prior run's work being re-reviewed). Only
  // bail when there is genuinely nothing on the branch to review. ──
  if (
    impl.commits.length === 0 &&
    !branchAheadOfBase(branch, deps.baseBranch)
  ) {
    console.log(
      `Issue #${picked.number}: implementer made no commits; leaving it open.`,
    );
    return true;
  }

  // ── 4. REVIEW — fresh session, reuses the worktree so it sees impl's work ──
  const review = await runFn({
    name: 'review',
    sandbox,
    agent: workerAgent,
    hooks: fullHooks,
    promptArgs,
    promptFile: REVIEW_PROMPT_FILE,
    branchStrategy,
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging,
  });

  // ── 5. EDIT — resume the review session so the editor has its full context ──
  // resume() re-runs run() with the review phase's options spread in but the
  // prompt forced inline, and Sandcastle rejects an inline prompt that still
  // carries promptArgs. The edit prompt uses no {{placeholders}}, so clear the
  // inherited promptArgs to keep the inline prompt valid.
  await review.resume!(readEditPrompt(), {
    promptArgs: undefined,
    hooks: fullHooks,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging,
  });

  // ── 6. FINALIZE on the host — the merge gate ──
  exec('git', ['merge', '--no-ff', branch]);
  exec('git', ['push']);
  exec('gh', [
    'issue',
    'close',
    String(picked.number),
    '--reason',
    'completed',
  ]);
  return true;
}

/**
 * Reads an issue title from GitHub for forced-issue runs.
 *
 * @param issue GitHub issue number.
 * @return The issue title, or an empty string when GitHub returns none.
 */
function fetchIssueTitle(issue: number): string {
  return execFileSync(
    'gh',
    ['issue', 'view', String(issue), '--json', 'title', '--jq', '.title'],
    {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'inherit'],
    },
  ).trim();
}

/**
 * Configures and launches a Sandcastle agent run.
 *
 * Prepares the host (builds the sandbox image if needed, resolves a GitHub
 * token), then hands a fully-assembled options object to Sandcastle's `run()`.
 */
async function main(): Promise<void> {
  // Parse the command line first so invalid flags fail before any host work.
  const {smoke, stdout, iterations, issue, prd} = parseCliOptions(
    process.argv.slice(2),
  );

  // Prepare the host before starting the run. Order matters: build the image
  // first, then resolve credentials.
  ensureDockerImageBuilt();
  const githubToken = resolveGitHubToken();
  const logging = stdout ? ({type: 'stdout'} as const) : undefined;

  if (smoke) {
    // Smoke mode keeps the original single-run shape: a lightweight prompt in
    // a temporary worktree, with a completion signal the prompt never prints
    // so --iterations N actually runs N smoke iterations.
    await run({
      name: 'smoke',
      sandbox: buildSandbox(githubToken),
      agent: buildAgent(WORKER_AGENT),
      promptFile: './.sandcastle/prompt.smoke.md',
      maxIterations: iterations,
      branchStrategy: {type: 'merge-to-head'},
      copyToWorktree: [],
      completionSignal: SMOKE_COMPLETION_SIGNAL,
      logging,
      hooks: buildHooks(false),
    });
    return;
  }

  // Normal mode: process up to `iterations` issues, each through the full
  // plan → implement → review → resume-edit → merge pipeline. The issue branch
  // is cut from, and merged back into, the branch currently checked out.
  const baseBranch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], {
    encoding: 'utf8',
  }).trim();

  if (issue !== undefined) {
    await runPipeline({
      githubToken,
      baseBranch,
      logging,
      forcedIssue: {number: issue, title: fetchIssueTitle(issue)},
    });
    return;
  }

  for (let issue = 1; issue <= iterations; issue += 1) {
    const processed = await runPipeline({githubToken, baseBranch, logging, prd});
    if (!processed) {
      break;
    }
  }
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
