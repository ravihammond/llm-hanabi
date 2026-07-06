/**
 * @fileoverview Run the Sandcastle agent loop against the llm-hanabi repository.
 *
 * Sandcastle launches a Codex coding agent inside a Docker-capable Sandcastle
 * Sandbox, points it at a prompt file, and lets it iterate on the repository.
 * This single module owns the whole host side: command-line parsing, the
 * `gh`/Docker host adapters, the
 * builders that assemble a run, and the phase pipeline that drives the
 * planner → implement → review → merge pipeline.
 *
 * Usage:
 *
 *   Normal mode (loop plan → implement/review → merge cycles until no issues remain):
 *     npm run sandcastle
 *
 *   Normal mode with live stdout logging:
 *     npm run sandcastle -- --stdout
 *
 *   Normal mode capped at N cycles (default 10):
 *     npm run sandcastle -- --iterations 5
 *
 *   Normal mode for a specific issue (bypasses the planner, one cycle):
 *     npm run sandcastle -- --issue 37
 *
 *   Restrict planner candidates to children of a given PRD:
 *     npm run sandcastle -- --prd 50
 *
 * Normal mode follows Matt Pocock's parallel-cycle model: a planner picks all
 * unblocked issues, each is implemented and reviewed/fixed on its own branch,
 * then ONE merge agent merges every completed branch into the current host
 * branch and closes its issue. Nothing is pushed — review the finished PRD and
 * `git push` by hand.
 *
 * Codex auth is expected to already be prepared on the host at:
 *   ~/.codex/auth.json
 */

import { execFileSync } from 'node:child_process';

import {
  codex,
  createSandbox,
  run,
  type RunOptions,
  type Sandbox,
  type SandboxRunOptions,
  type SandboxRunResult,
} from '@ai-hero/sandcastle';
import {
  Command,
  CommanderError,
  InvalidArgumentError,
} from '@commander-js/extra-typings';

import { dockerCompose } from './docker-compose.ts';

/** A Codex model plus reasoning effort, named so phases can pick deliberately. */
interface AgentSpec {
  /** Codex model id (e.g. `gpt-5.4`). */
  readonly model: string;
  /** Reasoning effort level. */
  readonly effort: 'low' | 'medium' | 'high' | 'xhigh';
}

/** Runtime knobs for the production Sandcastle pipeline. */
export interface PipelineConfig {
  /** Stable Compose project used by the production Sandcastle pipeline. */
  readonly projectName: string;
  /** Prompt files for each pipeline phase. */
  readonly promptFiles: {
    readonly plan: string;
    readonly implement: string;
    readonly review: string;
    readonly merge: string;
  };
  /** Completion signal the prompts emit when finished. */
  readonly completionSignal: string;
  /** Dependency setup commands run when a phase needs the project environment. */
  readonly installCommands: readonly {
    readonly command: string;
    readonly timeoutMs: number;
  }[];
  /** Codex model selections for lightweight planning and engineering work. */
  readonly agents: {
    readonly planner: AgentSpec;
    readonly worker: AgentSpec;
  };
  /** Maximum number of issues worked concurrently within a cycle. */
  readonly maxParallel: number;
  /** Default cap on plan → implement/review → merge cycles. */
  readonly maxCycles: number;
  /** Per-phase upper bounds; completion signals can stop phases earlier. */
  readonly phaseIterations: {
    readonly plan: number;
    readonly implement: number;
    readonly review: number;
    readonly merge: number;
  };
}

export const DEFAULT_PIPELINE_CONFIG = {
  projectName: 'sandcastle-llm-hanabi-main',
  promptFiles: {
    plan: './.sandcastle/plan-prompt.md',
    implement: './.sandcastle/implement-prompt.md',
    review: './.sandcastle/review-prompt.md',
    merge: './.sandcastle/merge-prompt.md',
  },
  completionSignal: 'COMPLETE',
  installCommands: [
    // npm can be slow after a fresh Docker image rebuild.
    { command: 'npm ci', timeoutMs: 180_000 },
    // uv may need to build or verify a fresh Linux virtualenv in Docker.
    { command: 'uv sync --locked', timeoutMs: 300_000 },
  ],
  agents: {
    // Planning is lightweight analysis — a smaller, cheaper model is enough.
    planner: { model: 'gpt-5.4', effort: 'medium' },
    // Implement/review/edit do the real engineering work.
    worker: { model: 'gpt-5.5', effort: 'medium' },
  },
  // The executor is a real concurrency-limited pool, but production stays
  // serial so one Docker-capable Compose sandbox pair is active at a time.
  maxParallel: 1,
  maxCycles: 10,
  phaseIterations: {
    plan: 1,
    // A no-commit implement run is retried on the next cycle.
    implement: 1,
    review: 1,
    // Merge may need turns for conflict resolution and verification.
    merge: 5,
  },
} as const satisfies PipelineConfig;

export const PLANNER_AGENT: AgentSpec = DEFAULT_PIPELINE_CONFIG.agents.planner;
export const WORKER_AGENT: AgentSpec = DEFAULT_PIPELINE_CONFIG.agents.worker;

// ──────────────────────────── Issue & plan parsing ───────────────────────────

/** A single issue selected by the planner phase. */
interface PickedIssue {
  /** GitHub issue number to work on. */
  readonly number: number;
  /** Issue title (best-effort; defaults to empty when absent). */
  readonly title: string;
  /** Deterministic worktree branch (`sandcastle/issue-N`). */
  readonly branch: string;
}

/** An open, agent-ready issue fetched from GitHub as a planner candidate. */
interface ReadyIssue {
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
 * @return A Markdown bullet list, or `(none)` when empty.
 */
function formatEligibleIssues(issues: readonly ReadyIssue[]): string {
  if (issues.length === 0) {
    return '(none)';
  }
  return issues.map((issue) => `- #${issue.number} — ${issue.title}`).join('\n');
}

/**
 * Extracts the planner's chosen issues from its stdout.
 *
 * The planner emits a single
 * `<plan>{"issues": [{"number": N, "title": "...", "branch": "..."}]}</plan>`
 * block (Matt Pocock's schema). Each entry needs a numeric `number`; the title
 * defaults to empty and the branch defaults to `sandcastle/issue-N` when absent.
 * A missing block, malformed JSON, a non-array `issues`, or a missing `issues`
 * key all yield an empty array ("nothing to do").
 *
 * @return The picked issues, in plan order; empty when no valid plan was emitted.
 */
export function parsePlan(stdout: string): PickedIssue[] {
  const match = stdout.match(/<plan>([\s\S]*?)<\/plan>/);
  if (!match) {
    return [];
  }

  let payload: unknown;
  try {
    payload = JSON.parse(match[1]);
  } catch {
    return [];
  }

  if (typeof payload !== 'object' || payload === null) {
    return [];
  }
  const issues = (payload as { issues?: unknown }).issues;
  if (!Array.isArray(issues)) {
    return [];
  }

  const picked: PickedIssue[] = [];
  for (const item of issues) {
    if (typeof item !== 'object' || item === null) {
      continue;
    }
    const { number, title, branch } = item as {
      number?: unknown;
      title?: unknown;
      branch?: unknown;
    };
    if (typeof number !== 'number') {
      continue;
    }
    picked.push({
      number,
      title: typeof title === 'string' ? title : '',
      branch:
        typeof branch === 'string' && branch
          ? branch
          : `sandcastle/issue-${number}`,
    });
  }
  return picked;
}

// ─────────────────────────────── Host adapters ───────────────────────────────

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
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] },
  );
  return JSON.parse(stdout) as ReadyIssue[];
}

/**
 * Reads an issue title from GitHub for forced-issue runs.
 *
 * @return The issue title, or an empty string when GitHub returns none.
 */
function fetchIssueTitle(issue: number): string {
  return execFileSync(
    'gh',
    ['issue', 'view', String(issue), '--json', 'title', '--jq', '.title'],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] },
  ).trim();
}

// ─────────────────────────────── Run builders ────────────────────────────────

/** Result of a Sandcastle `run`. */
type RunResult = Awaited<ReturnType<typeof run>>;

/**
 * Builds the Compose-backed Docker-capable sandbox provider shared by every
 * phase.
 *
 * @param githubToken Token exposed to the agent as `GH_TOKEN`.
 */
function buildSandbox(config: PipelineConfig, githubToken: string) {
  return dockerCompose({
    projectName: config.projectName,
    submodules: 'recursive',
    env: { GH_TOKEN: githubToken },
    mounts: [
      {
        hostPath: '~/.codex/auth.json',
        sandboxPath: '/home/agent/.codex/auth.json',
        readonly: true,
      },
      {
        // Mount user-managed skills at $HOME/.agents/skills, which Codex
        // scans automatically for user-scoped skills.
        hostPath: '~/.agents',
        sandboxPath: '/home/agent/.agents',
        readonly: true,
      },
    ],
    worktreeMountServices: ['docker'],
  });
}

/**
 * Builds a Codex agent from an {@link AgentSpec}.
 */
function buildAgent(spec: AgentSpec) {
  return codex(spec.model, {
    effort: spec.effort,
    env: { CODEX_HOME: '/home/agent/.codex' },
  });
}

/**
 * Builds the sandbox-ready hooks.
 *
 * @param installDeps When true, install Node and Python dependencies.
 *     The planner phase skips this (analysis only); implement/review/merge need
 *     the project environment. With branch-strategy worktree reuse the install
 *     is a fast verify on later phases.
 */
function buildHooks(config: PipelineConfig, installDeps: boolean) {
  const onSandboxReady = installDeps ? [...config.installCommands] : [];
  return { sandbox: { onSandboxReady } };
}

// ───────────────────────────── Pipeline phases ───────────────────────────────

/** Dependencies for {@link runPipeline}; optional adapters override host defaults. */
export interface PipelineDeps {
  /** GitHub token exposed to every phase's sandbox. */
  readonly githubToken: string;
  /** Host branch issue branches are cut from and merged back into. */
  readonly baseBranch: string;
  /** Logging mode forwarded to each agent run. */
  readonly logging?: RunOptions['logging'];
  /** One-shot agent runner (defaults to the real Sandcastle `run`). */
  readonly run?: typeof run;
  /** Reusable sandbox factory for implement/review pairs. */
  readonly createSandbox?: typeof createSandbox;
  /** Builds an agent from a spec (defaults to the real Codex factory). */
  readonly makeAgent?: (spec: AgentSpec) => ReturnType<typeof buildAgent>;
  /**
   * Specific issues to run, bypassing the planner phase (used by `--issue N`).
   * When set, these are processed directly and the planner never runs.
   */
  readonly forcedIssues?: readonly PickedIssue[];
  /**
   * PRD/parent issue number. When set, the planner's candidate set is narrowed
   * to issues whose `## Parent` points at this PRD.
   */
  readonly prd?: number;
  /** Fetches agent-ready issues (defaults to a host `gh issue list`). */
  readonly fetchIssues?: () => ReadyIssue[];
  /** Max issues worked concurrently (defaults to the pipeline config). */
  readonly maxParallel?: number;
  /** Pipeline configuration; defaults to {@link DEFAULT_PIPELINE_CONFIG}. */
  readonly config?: PipelineConfig;
}

export type CycleDeps = PipelineDeps;

type SandboxProvider = ReturnType<typeof buildSandbox>;
type OneShotPhaseSpec = Omit<
  RunOptions,
  'sandbox' | 'logging' | 'completionSignal'
>;
type IssuePhaseSpec = Omit<
  SandboxRunOptions,
  'logging' | 'completionSignal'
>;

/** Resolved runtime context shared by the pipeline phases. */
interface PipelineContext {
  readonly config: PipelineConfig;
  readonly baseBranch: string;
  readonly logging?: RunOptions['logging'];
  readonly runFn: typeof run;
  readonly createSandboxFn: typeof createSandbox;
  readonly makeAgent: (spec: AgentSpec) => ReturnType<typeof buildAgent>;
  readonly sandboxProvider: SandboxProvider;
  readonly fetchIssues: () => ReadyIssue[];
  readonly forcedIssues?: readonly PickedIssue[];
  readonly prd?: number;
  readonly maxParallel: number;
}

/** The outcome of working a single issue within a cycle. */
interface IssueResult {
  /** The issue that was worked. */
  readonly issue: PickedIssue;
  /** Commits produced this run by implement (and review, when it ran). */
  readonly commits: SandboxRunResult['commits'];
}

interface ImplementResult extends IssueResult {
  /** Warm Sandcastle sandbox kept alive for the review phase. */
  readonly sandbox: Sandbox;
}

function createPipelineContext(deps: PipelineDeps): PipelineContext {
  const config = deps.config ?? DEFAULT_PIPELINE_CONFIG;
  return {
    config,
    baseBranch: deps.baseBranch,
    logging: deps.logging,
    runFn: deps.run ?? run,
    createSandboxFn: deps.createSandbox ?? createSandbox,
    makeAgent: deps.makeAgent ?? buildAgent,
    sandboxProvider: buildSandbox(config, deps.githubToken),
    fetchIssues: deps.fetchIssues ?? fetchReadyIssues,
    forcedIssues: deps.forcedIssues,
    prd: deps.prd,
    maxParallel: deps.maxParallel ?? config.maxParallel,
  };
}

function runOneShotPhase(
  ctx: PipelineContext,
  spec: OneShotPhaseSpec,
): Promise<RunResult> {
  return ctx.runFn({
    ...spec,
    sandbox: ctx.sandboxProvider,
    logging: ctx.logging,
    completionSignal: ctx.config.completionSignal,
  } as RunOptions);
}

function runIssuePhase(
  ctx: PipelineContext,
  sandbox: Sandbox,
  spec: IssuePhaseSpec,
): Promise<SandboxRunResult> {
  return sandbox.run({
    ...spec,
    logging: ctx.logging,
    completionSignal: ctx.config.completionSignal,
  } as SandboxRunOptions);
}

/**
 * Builds a concurrency limiter that runs at most `max` tasks at once.
 *
 * Mirrors the semaphore in Matt Pocock's `run.ts`: a `running` counter plus a
 * queue of waiters. The returned function waits for a slot, runs its task, and
 * releases the slot even if the task throws, so a failing issue never starves
 * the pool.
 *
 * @param max Maximum number of concurrent tasks (>= 1).
 * @return A function that schedules a task under the limit.
 */
function makeLimiter(max: number) {
  let running = 0;
  const queue: (() => void)[] = [];
  const acquire = () =>
    running < max
      ? ((running += 1), Promise.resolve())
      : new Promise<void>((resolve) => queue.push(resolve));
  const release = () => {
    running -= 1;
    const next = queue.shift();
    if (next) {
      running += 1;
      next();
    }
  };
  return async <T>(task: () => Promise<T>): Promise<T> => {
    await acquire();
    try {
      return await task();
    } finally {
      release();
    }
  };
}

function issuePromptArgs(issue: PickedIssue, baseBranch: string) {
  return {
    ISSUE_NUMBER: String(issue.number),
    ISSUE_TITLE: issue.title,
    BRANCH: issue.branch,
    BASE_BRANCH: baseBranch,
  };
}

/**
 * Selects the issues to work this cycle: the forced set, or the planner's pick
 * from the host-filtered candidates.
 *
 * @return The picked issues, or `undefined` when there are no eligible
 *     candidates at all (a stop reason has already been logged).
 */
async function runPlan(
  ctx: PipelineContext,
): Promise<readonly PickedIssue[] | undefined> {
  if (ctx.forcedIssues) {
    return ctx.forcedIssues;
  }

  // Resolve the candidate set on the host so eligibility is a hard guarantee:
  // fetch agent-ready issues, then narrow to children of the PRD when given.
  const eligibleIssues =
    ctx.prd === undefined
      ? ctx.fetchIssues()
      : filterByParent(ctx.fetchIssues(), ctx.prd);

  if (eligibleIssues.length === 0) {
    console.log(
      ctx.prd === undefined
        ? 'No agent-ready issues; stopping.'
        : `No agent-ready issues with parent PRD #${ctx.prd}; stopping.`,
    );
    return undefined;
  }

  const plan = await runOneShotPhase(ctx, {
    name: 'planner',
    agent: ctx.makeAgent(ctx.config.agents.planner),
    hooks: buildHooks(ctx.config, false),
    promptFile: ctx.config.promptFiles.plan,
    promptArgs: {
      PRD_CONTEXT:
        ctx.prd === undefined
          ? ''
          : `These candidates are the implementation children of PRD #${ctx.prd}.`,
      ELIGIBLE_ISSUES: formatEligibleIssues(eligibleIssues),
    },
    maxIterations: ctx.config.phaseIterations.plan,
  });
  return parsePlan(plan.stdout);
}

/**
 * Implements one issue inside a reusable Sandcastle sandbox on the issue branch.
 *
 * The sandbox is returned open so review can reuse the warm container and same
 * branch. Callers must close it after review is skipped or finished.
 */
async function runImplement(
  ctx: PipelineContext,
  issue: PickedIssue,
): Promise<ImplementResult> {
  const promptArgs = issuePromptArgs(issue, ctx.baseBranch);

  const sandbox = await ctx.createSandboxFn({
    branch: issue.branch,
    baseBranch: ctx.baseBranch,
    sandbox: ctx.sandboxProvider,
    hooks: buildHooks(ctx.config, true),
  });

  try {
    const impl = await runIssuePhase(ctx, sandbox, {
      name: 'implement',
      agent: ctx.makeAgent(ctx.config.agents.worker),
      promptArgs,
      promptFile: ctx.config.promptFiles.implement,
      maxIterations: ctx.config.phaseIterations.implement,
    });
    return { issue, sandbox, commits: [...(impl.commits ?? [])] };
  } catch (error) {
    await sandbox.close();
    throw error;
  }
}

/**
 * Reviews and fixes one implemented issue in the same warm sandbox.
 */
async function runReview(
  ctx: PipelineContext,
  implemented: ImplementResult,
): Promise<IssueResult> {
  const promptArgs = issuePromptArgs(implemented.issue, ctx.baseBranch);
  const review = await runIssuePhase(ctx, implemented.sandbox, {
    name: 'review',
    agent: ctx.makeAgent(ctx.config.agents.worker),
    promptArgs: {
      ISSUE_NUMBER: promptArgs.ISSUE_NUMBER,
      BRANCH: promptArgs.BRANCH,
      BASE_BRANCH: promptArgs.BASE_BRANCH,
    },
    promptFile: ctx.config.promptFiles.review,
    maxIterations: ctx.config.phaseIterations.review,
  });
  return { issue: implemented.issue, commits: [...(review.commits ?? [])] };
}

/**
 * Runs the implement/review phase pair for one issue.
 */
async function runIssueWork(
  ctx: PipelineContext,
  issue: PickedIssue,
): Promise<IssueResult> {
  const implemented = await runImplement(ctx, issue);
  try {
    const commits = [...implemented.commits];

    // No commits ⇒ nothing to review or merge (Matt's gate). Leave the branch for
    // a later cycle and report no commits so the issue stays out of the merge set.
    if (commits.length === 0) {
      console.log(
        `Issue #${issue.number}: implement produced no commits this run; skipping review.`,
      );
      return { issue, commits };
    }

    const review = await runReview(ctx, implemented);
    commits.push(...(review.commits ?? []));
    return { issue, commits };
  } finally {
    await implemented.sandbox.close();
  }
}

/**
 * Runs ONE merge agent over every completed issue branch.
 */
async function runMerge(
  ctx: PipelineContext,
  completed: readonly IssueResult[],
): Promise<void> {
  // Runs in a merge-to-head worktree cut from the base branch, so its merge
  // commit folds back onto the host's checked-out branch. The agent merges each
  // branch, resolves conflicts, re-verifies tests, and closes the issues (and any
  // parent PRD it completes) itself. Following Matt Pocock's model the host never
  // pushes — completed work stays committed locally for you to review and push by
  // hand once the whole PRD is finished.
  if (completed.length === 0) {
    console.log('No issues completed this cycle; nothing to merge.');
    return;
  }

  await runOneShotPhase(ctx, {
    name: 'merge',
    agent: ctx.makeAgent(ctx.config.agents.worker),
    hooks: buildHooks(ctx.config, true),
    promptArgs: {
      BRANCHES: completed.map((c) => `- ${c.issue.branch}`).join('\n'),
      ISSUES: completed
        .map((c) => `- #${c.issue.number}: ${c.issue.title}`)
        .join('\n'),
    },
    promptFile: ctx.config.promptFiles.merge,
    branchStrategy: { type: 'merge-to-head' },
    maxIterations: ctx.config.phaseIterations.merge,
  });

  console.log(
    `Cycle merged ${completed.length} issue(s) locally and closed them. Nothing pushed — review and push by hand when the PRD is complete.`,
  );
}

/**
 * Runs one plan → implement/review → merge cycle.
 *
 * @return The number of issues planned this cycle (0 ⇒ the outer loop stops).
 */
async function runPipelineCycle(ctx: PipelineContext): Promise<number> {
  const issues = await runPlan(ctx);
  if (issues === undefined) {
    return 0;
  }
  if (issues.length === 0) {
    console.log('Planner selected no unblocked issues; stopping.');
    return 0;
  }

  console.log(
    `Planned ${issues.length} issue(s): ${issues
      .map((issue) => `#${issue.number}`)
      .join(', ')}`,
  );

  const limit = makeLimiter(ctx.maxParallel);
  const settled = await Promise.allSettled(
    issues.map((issue) => limit(() => runIssueWork(ctx, issue))),
  );

  const completed = settled
    .filter(
      (result): result is PromiseFulfilledResult<IssueResult> =>
        result.status === 'fulfilled' && result.value.commits.length > 0,
    )
    .map((result) => result.value);

  for (const result of settled) {
    if (result.status === 'rejected') {
      console.error(`An issue failed this cycle: ${result.reason}`);
    }
  }

  await runMerge(ctx, completed);
  return issues.length;
}

/**
 * Runs one plan → implement/review → merge cycle.
 */
export async function runCycle(deps: CycleDeps): Promise<number> {
  return runPipelineCycle(createPipelineContext(deps));
}

/**
 * Repeatedly runs {@link runPlan}, {@link runImplement}, {@link runReview}, and
 * {@link runMerge} until a cycle plans no issues or the cycle cap is reached.
 * Each cycle re-plans, so completed (and now-closed) issues drop out of the
 * candidate set and the loop converges.
 */
export async function runPipeline(
  deps: PipelineDeps,
  maxCycles?: number,
): Promise<void> {
  const ctx = createPipelineContext(deps);
  const cycleLimit = maxCycles ?? ctx.config.maxCycles;
  for (let cycle = 1; cycle <= cycleLimit; cycle += 1) {
    console.log(`── Cycle ${cycle}/${cycleLimit} ──`);
    const planned = await runPipelineCycle(ctx);
    if (planned === 0) {
      break;
    }
  }
}

/**
 * Compatibility wrapper around {@link runPipeline}.
 *
 * Repeatedly runs {@link runCycle} until a cycle plans no issues or the cycle cap
 * is reached. Each cycle re-plans, so completed (and now-closed) issues drop out
 * of the candidate set and the loop converges. Mirrors Matt Pocock's outer loop.
 *
 * @param maxCycles Upper bound on cycles for this invocation.
 */
export async function runCycles(
  deps: CycleDeps,
  maxCycles: number,
): Promise<void> {
  await runPipeline(deps, maxCycles);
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

function parseOptions() {
  const command = new Command()
    .name('sandcastle')
    .description('Configure and launch a Sandcastle agent run.')
    .option('--stdout', 'Stream sandbox logs live to stdout.', false)
    .option(
      '--iterations <count>',
      'Override the maximum number of plan/implement-review/merge cycles.',
      (value) => {
        const parsed = Number.parseInt(value, 10);
        if (!Number.isFinite(parsed) || parsed < 1) {
          throw new InvalidArgumentError('Expected a positive integer.');
        }
        return parsed;
      },
    )
    .option(
      '--issue <number>',
      'Run one specific GitHub issue and bypass planner selection.',
      (value) => {
        const parsed = Number.parseInt(value, 10);
        if (!Number.isFinite(parsed) || parsed < 1) {
          throw new InvalidArgumentError('Expected a positive integer.');
        }
        return parsed;
      },
    )
    .option(
      '--prd <number>',
      'Restrict planner selection to issues whose parent is this PRD issue.',
      (value) => {
        const parsed = Number.parseInt(value, 10);
        if (!Number.isFinite(parsed) || parsed < 1) {
          throw new InvalidArgumentError('Expected a positive integer.');
        }
        return parsed;
      },
    )
    .exitOverride()
    .parse(process.argv.slice(2), { from: 'user' });
  return command.opts();
}

/**
 * Configures and launches a Sandcastle agent run.
 *
 * Resolves host credentials, then dispatches to the phase-based pipeline.
 */
async function main(): Promise<void> {
  const options = parseOptions();

  const githubToken = resolveGitHubToken();
  const logging = options.stdout ? ({ type: 'stdout' } as const) : undefined;

  // Normal mode: loop plan → implement/review → merge cycles. Each issue's
  // branch is cut from, and merged back into, the branch currently checked out;
  // nothing is pushed.
  const baseBranch = execFileSync('git', ['rev-parse', '--abbrev-ref', 'HEAD'], {
    encoding: 'utf8',
  }).trim();

  // A forced issue bypasses the planner and runs a single cycle over just it.
  if (options.issue !== undefined) {
    await runPipeline(
      {
        githubToken,
        baseBranch,
        logging,
        forcedIssues: [
          {
            number: options.issue,
            title: fetchIssueTitle(options.issue),
            branch: `sandcastle/issue-${options.issue}`,
          },
        ],
      },
      1,
    );
    return;
  }

  await runPipeline(
    { githubToken, baseBranch, logging, prd: options.prd },
    options.iterations ?? DEFAULT_PIPELINE_CONFIG.maxCycles,
  );
}

// Run only when executed directly (e.g. `tsx main.mts`), not when imported as a
// module. `import.meta.main` is true only for the program's entry module.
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
