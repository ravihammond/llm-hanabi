import { execFileSync } from "node:child_process";
import {
  existsSync,
  mkdirSync,
  readFileSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import {
  codex,
  createSandbox,
  run,
  type CreateSandboxOptions,
  type PromptArgs,
  type RunOptions,
  type Sandbox,
} from "@ai-hero/sandcastle";
import { docker, type DockerOptions } from "@ai-hero/sandcastle/sandboxes/docker";

const IMAGE_NAME = "sandcastle:llm-hanabi";
const SMOKE_COMPLETION_SIGNAL = "__SANDCASTLE_SMOKE_DO_NOT_STOP__";
const NORMAL_COMPLETION_SIGNAL = "COMPLETE";

export interface CliOptions {
  isSmoke: boolean;
  iterations: number;
  useStdoutLogging: boolean;
}

export interface GitHubIssue {
  number: number;
  title: string;
  body: string;
  labels: { name: string }[];
  comments: { body: string }[];
}

export interface SelectedIssue {
  number: number;
  title: string;
  body: string;
  comments: string[];
  branch: string;
}

export interface PlanIssue {
  number: number;
  title: string;
  branch: string;
}

export interface PlanResult {
  issues: PlanIssue[];
}

export interface ReviewResult {
  verdict: "approved" | "blocked";
  summary: string;
  checksRun: string[];
  skippedChecks: string[];
  blockers: string[];
  prdNotes: string[];
  artifactPolicy: string;
  remoteBranchReady: boolean;
  issueComment: string;
}

type ExecFileString = (command: string, args: string[]) => string;

function getArgValue(args: readonly string[], name: string) {
  const equalsPrefix = `${name}=`;
  const equalsArg = args.find((arg) => arg.startsWith(equalsPrefix));

  if (equalsArg) {
    return equalsArg.slice(equalsPrefix.length);
  }

  const index = args.indexOf(name);

  if (index === -1) {
    return undefined;
  }

  return args[index + 1];
}

export function parseCliOptions(args = process.argv.slice(2)): CliOptions {
  const isSmoke = args.includes("--smoke");
  const rawIterations = getArgValue(args, "--iterations");
  const iterations = rawIterations ? Number(rawIterations) : 1;

  if (!Number.isInteger(iterations) || iterations < 1) {
    throw new Error(
      `Invalid --iterations value: ${rawIterations}. Expected a positive integer.`,
    );
  }

  return {
    isSmoke,
    iterations,
    useStdoutLogging: args.includes("--stdout"),
  };
}

function isBlockedIssue(issue: GitHubIssue) {
  return issue.labels.some((label) => label.name.toLowerCase() === "blocked");
}

export function selectPlannedIssue(
  plannedIssues: readonly PlanIssue[],
  readyIssues: readonly GitHubIssue[],
): SelectedIssue | undefined {
  const readyByNumber = new Map(
    readyIssues
      .filter((issue) => !isBlockedIssue(issue))
      .map((issue) => [issue.number, issue]),
  );
  const planned = plannedIssues.find((issue) =>
    readyByNumber.has(issue.number),
  );

  if (!planned) {
    return undefined;
  }

  const selected = readyByNumber.get(planned.number)!;

  return {
    number: selected.number,
    title: planned.title || selected.title,
    body: selected.body,
    comments: selected.comments.map((comment) => comment.body),
    branch: planned.branch,
  };
}

export function listReadyIssues(
  execFile: ExecFileString = (command, args) =>
    execFileSync(command, args, { encoding: "utf8" }),
): GitHubIssue[] {
  const output = execFile("gh", [
    "issue",
    "list",
    "--state",
    "open",
    "--label",
    "ready-for-agent",
    "--limit",
    "100",
    "--json",
    "number,title,body,labels,comments",
  ]);

  return JSON.parse(output) as GitHubIssue[];
}

export function parsePlanResult(stdout: string): PlanResult {
  const planMatch = stdout.match(/<plan>([\s\S]*?)<\/plan>/);

  if (!planMatch) {
    throw new Error(`Planner did not produce a <plan> tag.\n\n${stdout}`);
  }

  return JSON.parse(planMatch[1]) as PlanResult;
}

export function buildPlannerRunOptions(input: {
  githubToken: string;
  logging?: RunOptions["logging"];
}): RunOptions {
  return {
    sandbox: docker(buildDockerOptions(input.githubToken)),
    name: "Planner",
    agent: codex("gpt-5.4", {
      effort: "high",
    }),
    promptFile: "./.sandcastle/plan-prompt.md",
    maxIterations: 1,
    logging: input.logging,
    hooks: {
      sandbox: {
        onSandboxReady: [
          {
            command: codexAuthSetupCommand(true),
          },
        ],
      },
    },
  };
}

async function planReadyIssues(input: {
  githubToken: string;
  logging?: RunOptions["logging"];
}): Promise<PlanIssue[]> {
  const plan = await run(buildPlannerRunOptions(input));
  return parsePlanResult(plan.stdout).issues;
}

function findMarkdownPathReferences(text: string) {
  const matches = text.matchAll(/(?:^|[\s`'"(])((?:\.{1,2}|\/)[^\s`'")]+\.md)\b/g);
  return [...matches].map((match) => match[1]);
}

function readLinkedContext(issue: SelectedIssue) {
  const references = [
    ...findMarkdownPathReferences(issue.body),
    ...issue.comments.flatMap(findMarkdownPathReferences),
  ];
  const uniqueReferences = [...new Set(references)];

  return uniqueReferences
    .filter((path) => existsSync(path))
    .map((path) => `# ${path}\n\n${readFileSync(path, "utf8")}`)
    .join("\n\n---\n\n");
}

export function buildIssuePromptArgs(input: {
  issue: SelectedIssue;
}): PromptArgs {
  return {
    ISSUE_NUMBER: String(input.issue.number),
    ISSUE_TITLE: input.issue.title,
    ISSUE_BODY: input.issue.body,
    ISSUE_COMMENTS: input.issue.comments.join("\n\n---\n\n"),
    ISSUE_BRANCH: input.issue.branch,
    BRANCH: input.issue.branch,
    LINKED_CONTEXT: readLinkedContext(input.issue),
  };
}

function ensureDockerImage() {
  try {
    execFileSync("docker", [
      "image",
      "inspect",
      IMAGE_NAME,
      "--format",
      "{{.Id}}",
    ], {
      stdio: ["ignore", "ignore", "ignore"],
    });

    console.log(
      `Docker image ${IMAGE_NAME} already exists. Rebuild it manually after Dockerfile changes.`,
    );
  } catch {
    console.log(`Docker image ${IMAGE_NAME} is missing; building it now...`);

    execFileSync("npx", [
      "sandcastle",
      "docker",
      "build-image",
      "--image-name",
      IMAGE_NAME,
    ], {
      stdio: "inherit",
    });
  }
}

function getGitHubToken() {
  const tokenFromEnv = process.env.GH_TOKEN?.trim();

  if (tokenFromEnv) {
    return tokenFromEnv;
  }

  try {
    return execFileSync("gh", ["auth", "token"], {
      encoding: "utf8",
      stdio: ["ignore", "pipe", "inherit"],
    }).trim();
  } catch {
    throw new Error(
      "Could not get a GitHub token. Run `gh auth login`, or set GH_TOKEN before running Sandcastle.",
    );
  }
}

function codexAuthSetupCommand(isSmoke: boolean) {
  const copyAuth =
    "set -eu && rm -rf /home/agent/.codex && mkdir -p /home/agent/.codex && for item in auth.json config.toml AGENTS.md rules; do if [ -e \"/home/agent/.codex-host/$item\" ]; then cp -R \"/home/agent/.codex-host/$item\" /home/agent/.codex/; fi; done && if id agent >/dev/null 2>&1; then chown -R agent:agent /home/agent/.codex 2>/dev/null || true; fi && chmod -R u+rwX /home/agent/.codex && test -s /home/agent/.codex/auth.json && test -s /home/agent/.codex/config.toml";

  if (isSmoke) {
    return copyAuth;
  }

  return `${copyAuth} && uv sync --locked`;
}

export interface BuildRunOptionsInput {
  cli: CliOptions;
  githubToken: string;
}

export interface BuildIssueSandboxOptionsInput {
  issue: SelectedIssue;
  githubToken: string;
}

export interface RealModeResult {
  status:
    | "implemented"
    | "reviewed"
    | "approved"
    | "blocked"
    | "extraction-failed"
    | "no-implementer-commits"
    | "no-suitable-issue";
  message: string;
  issue?: SelectedIssue;
  implementerCommits?: { sha: string }[];
  implementerStdout?: string;
  reviewerCommits?: { sha: string }[];
  reviewerStdout?: string;
  reviewResult?: ReviewResult;
  artifactPaths?: ReviewArtifactPaths;
  phaseLogPaths?: PhaseLogPaths;
  pushStatus?: "not-attempted" | "pushed";
  commentStatus?: "not-attempted" | "posted";
  closureStatus?: "not-attempted" | "closed";
}

export interface RunRealModeInput {
  githubToken: string;
  artifactRoot?: string;
  logging?: RunOptions["logging"];
  execFile?: ExecFileString;
  listIssues?: () => GitHubIssue[];
  planIssues?: () => Promise<PlanIssue[]>;
  createIssueSandbox?: (
    options: CreateSandboxOptions,
  ) => Promise<Pick<Sandbox, "close" | "run">>;
}

export interface ReviewArtifactPaths {
  reviewResultJson: string;
  summaryMarkdown: string;
  verdictText: string;
}

export interface PhaseLogPaths {
  implementer?: string;
  reviewer?: string;
  extractor?: string;
}

export interface FixtureBackedValidationResult {
  noSuitableIssue: RealModeResult;
  approvedIssue: RealModeResult;
  commands: string[][];
  phaseNames: string[];
  sandboxBranches: string[];
}

export interface RunLockHandle {
  path: string;
  release(): void;
}

function isRunningProcess(pid: number) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (error) {
    const code =
      typeof error === "object" && error !== null && "code" in error
        ? String(error.code)
        : "";

    if (code === "ESRCH") {
      return false;
    }

    throw error;
  }
}

export function acquireRunLock(repoRoot = process.cwd()): RunLockHandle {
  const sandcastleDir = join(repoRoot, ".sandcastle");
  const path = join(sandcastleDir, "run.lock");

  mkdirSync(sandcastleDir, { recursive: true });

  for (let attempt = 1; attempt <= 2; attempt += 1) {
    try {
      writeFileSync(
        path,
        `${JSON.stringify({ pid: process.pid, createdAt: new Date().toISOString() })}\n`,
        { flag: "wx" },
      );

      let released = false;

      return {
        path,
        release() {
          if (released) {
            return;
          }

          released = true;
          try {
            unlinkSync(path);
          } catch (error) {
            const code =
              typeof error === "object" && error !== null && "code" in error
                ? String(error.code)
                : "";

            if (code !== "ENOENT") {
              throw error;
            }
          }
        },
      };
    } catch (error) {
      const code =
        typeof error === "object" && error !== null && "code" in error
          ? String(error.code)
          : "";

      if (code !== "EEXIST") {
        throw error;
      }

      let existingPid: number | undefined;
      let couldReadOwner = false;

      try {
        const existing = JSON.parse(readFileSync(path, "utf8")) as {
          pid?: unknown;
        };
        const pid = Number(existing.pid);

        if (Number.isInteger(pid) && pid > 0) {
          existingPid = pid;
          couldReadOwner = true;
        }
      } catch {
        existingPid = undefined;
      }

      if (!couldReadOwner) {
        throw new Error(
          "Run lock exists but its owner could not be determined. Remove .sandcastle/run.lock only if you are sure no Sandcastle run is active.",
        );
      }

      if (existingPid !== undefined && isRunningProcess(existingPid)) {
        throw new Error(
          `Another Sandcastle run is already active for this repo (pid ${existingPid}).`,
        );
      }

      unlinkSync(path);
    }
  }

  throw new Error("Could not acquire the Sandcastle run lock.");
}

export function buildDockerOptions(githubToken: string): DockerOptions {
  return {
    imageName: IMAGE_NAME,
    env: {
      GH_TOKEN: githubToken,
      CODEX_HOME: "/home/agent/.codex",
      JAX_PLATFORMS: "cpu",
      MUJOCO_GL: "osmesa",
      PYGAME_HIDE_SUPPORT_PROMPT: "1",
      WANDB_MODE: "disabled",
    },
    mounts: [
      {
        hostPath: "~/.codex-shared",
        sandboxPath: "/home/agent/.codex-host",
        readonly: true,
      },
    ],
  };
}

export function buildIssueSandboxOptions(
  input: BuildIssueSandboxOptionsInput,
): CreateSandboxOptions {
  return {
    branch: input.issue.branch,
    sandbox: docker(buildDockerOptions(input.githubToken)),
    copyToWorktree: [],
    hooks: {
      sandbox: {
        onSandboxReady: [
          {
            command: codexAuthSetupCommand(false),
          },
        ],
      },
    },
  };
}

function buildImplementerRunOptions(input: {
  issue: SelectedIssue;
  logging?: RunOptions["logging"];
}): Parameters<Sandbox["run"]>[0] {
  return {
    name: "implementer",
    agent: codex("gpt-5.4", {
      effort: "high",
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),
    promptFile: "./.sandcastle/implement-prompt.md",
    promptArgs: buildIssuePromptArgs({ issue: input.issue }),
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging: input.logging,
  };
}

function formatCommits(commits: readonly { sha: string; message?: string }[]) {
  return commits
    .map((commit) =>
      commit.message ? `${commit.sha} ${commit.message}` : commit.sha,
    )
    .join("\n");
}

export function parseReviewResult(stdout: string): ReviewResult {
  const matches = [...stdout.matchAll(/<review_result>([\s\S]*?)<\/review_result>/g)];

  if (matches.length !== 1) {
    throw new Error(
      `Expected exactly one <review_result> block, found ${matches.length}.`,
    );
  }

  return JSON.parse(matches[0][1]) as ReviewResult;
}

export function validateReviewResult(result: ReviewResult): string[] {
  const errors: string[] = [];
  const arrayFields = [
    "checksRun",
    "skippedChecks",
    "blockers",
    "prdNotes",
  ] as const;
  const stringFields = ["summary", "artifactPolicy", "issueComment"] as const;

  if (result.verdict !== "approved" && result.verdict !== "blocked") {
    errors.push("verdict must be approved or blocked");
  }

  for (const field of arrayFields) {
    if (!Array.isArray(result[field])) {
      errors.push(`${field} must be an array`);
    }
  }

  for (const field of stringFields) {
    if (typeof result[field] !== "string") {
      errors.push(`${field} must be a string`);
    }
  }

  if (typeof result.remoteBranchReady !== "boolean") {
    errors.push("remoteBranchReady must be a boolean");
  }

  if (errors.length > 0) {
    return errors;
  }

  if (!result.issueComment.trim()) {
    errors.push("issueComment is required");
  }

  if (result.verdict === "approved") {
    if (!result.summary.trim()) {
      errors.push("approved verdict requires a non-empty summary");
    }

    if (
      result.checksRun.length === 0 &&
      result.skippedChecks.every((check) => !check.trim())
    ) {
      errors.push(
        "approved verdict requires checksRun or explicit skippedChecks justification",
      );
    }

    if (result.blockers.length > 0) {
      errors.push("approved verdict requires empty blockers");
    }

    if (!result.artifactPolicy.trim()) {
      errors.push("approved verdict requires artifact policy confirmation");
    }

    if (!result.remoteBranchReady) {
      errors.push("approved verdict requires remoteBranchReady");
    }
  }

  if (result.verdict === "blocked" && result.blockers.length === 0) {
    errors.push("blocked verdict requires non-empty blockers");
  }

  return errors;
}

export function writeReviewArtifacts(input: {
  artifactRoot?: string;
  issueNumber: number;
  result: ReviewResult;
  issue?: SelectedIssue;
  implementerCommits?: readonly { sha: string; message?: string }[];
  reviewerCommits?: readonly { sha: string; message?: string }[];
  phaseLogPaths?: PhaseLogPaths;
}): ReviewArtifactPaths {
  const issueArtifactDir = join(
    input.artifactRoot ?? ".sandcastle/artifacts",
    `issue-${input.issueNumber}`,
  );
  mkdirSync(issueArtifactDir, { recursive: true });

  const paths = {
    reviewResultJson: join(issueArtifactDir, "review_result.json"),
    summaryMarkdown: join(issueArtifactDir, "summary.md"),
    verdictText: join(issueArtifactDir, "verdict.txt"),
  };

  writeFileSync(
    paths.reviewResultJson,
    `${JSON.stringify(input.result, null, 2)}\n`,
  );
  writeFileSync(
    paths.summaryMarkdown,
    formatSummaryMarkdown({
      issue: input.issue,
      result: input.result,
      implementerCommits: input.implementerCommits ?? [],
      reviewerCommits: input.reviewerCommits ?? [],
      artifactPaths: paths,
      phaseLogPaths: input.phaseLogPaths,
    }),
  );
  writeFileSync(paths.verdictText, `${input.result.verdict}\n`);

  return paths;
}

export function writeExtractionFailureArtifacts(input: {
  artifactRoot?: string;
  issueNumber: number;
  error: string;
}): ReviewArtifactPaths {
  const issueArtifactDir = join(
    input.artifactRoot ?? ".sandcastle/artifacts",
    `issue-${input.issueNumber}`,
  );
  mkdirSync(issueArtifactDir, { recursive: true });

  const paths = {
    reviewResultJson: join(issueArtifactDir, "review_result.json"),
    summaryMarkdown: join(issueArtifactDir, "summary.md"),
    verdictText: join(issueArtifactDir, "verdict.txt"),
  };

  writeFileSync(
    paths.reviewResultJson,
    `${JSON.stringify(
      {
        verdict: "extraction-failed",
        error: input.error,
      },
      null,
      2,
    )}\n`,
  );
  writeFileSync(
    paths.summaryMarkdown,
    `# Review Result\n\nReview extraction failed after three attempts.\n\n${input.error}\n`,
  );
  writeFileSync(paths.verdictText, "extraction-failed\n");

  return paths;
}

function formatMarkdownList(items: readonly string[], emptyText: string) {
  if (items.length === 0) {
    return `- ${emptyText}`;
  }

  return items.map((item) => `- ${item}`).join("\n");
}

function formatCommitList(
  commits: readonly { sha: string; message?: string }[],
) {
  if (commits.length === 0) {
    return "- None";
  }

  return commits
    .map((commit) =>
      commit.message ? `- ${commit.sha} ${commit.message}` : `- ${commit.sha}`,
    )
    .join("\n");
}

function formatSummaryMarkdown(input: {
  issue?: SelectedIssue;
  result: ReviewResult;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  artifactPaths: ReviewArtifactPaths;
  phaseLogPaths?: PhaseLogPaths;
}) {
  const branchLine = input.issue
    ? `Remote branch: \`${input.issue.branch}\``
    : "Remote branch: not supplied";
  const issueLine = input.issue
    ? `Issue: #${input.issue.number} ${input.issue.title}`
    : "Issue: not supplied";

  return `# Review Result

${input.result.summary}

${issueLine}
${branchLine}
Verdict: \`${input.result.verdict}\`

## Commit Summary

Implementer commits:
${formatCommitList(input.implementerCommits)}

Reviewer commits:
${formatCommitList(input.reviewerCommits)}

## Checks

Checks run:
${formatMarkdownList(input.result.checksRun, "None reported")}

Skipped checks:
${formatMarkdownList(input.result.skippedChecks, "None")}

## Artifacts And Logs

- Review result JSON: \`${input.artifactPaths.reviewResultJson}\`
- Summary markdown: \`${input.artifactPaths.summaryMarkdown}\`
- Verdict text: \`${input.artifactPaths.verdictText}\`
- Implementer log: \`${input.phaseLogPaths?.implementer ?? "stdout logging or not captured"}\`
- Reviewer log: \`${input.phaseLogPaths?.reviewer ?? "stdout logging or not captured"}\`
- Extractor log: \`${input.phaseLogPaths?.extractor ?? "stdout logging or not captured"}\`

## PRD Notes

${formatMarkdownList(input.result.prdNotes, "None")}

## Artifact Policy

${input.result.artifactPolicy}

## Blockers

${formatMarkdownList(input.result.blockers, "None")}

## Closure Rationale

${input.result.verdict === "approved" ? "Approved by structured review extraction; runner may close as completed after pushing the branch and posting this summary." : "Blocked by structured review extraction; runner must leave the issue open."}

## Issue Comment

${input.result.issueComment}
`;
}

export function buildReviewPromptArgs(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
}): PromptArgs {
  return {
    ...buildIssuePromptArgs({ issue: input.issue }),
    IMPLEMENTER_COMMITS: formatCommits(input.implementerCommits),
    DIFF_CONTEXT:
      "Inspect the selected issue branch diff, changed files, and implementer commits in the sandbox before deciding the verdict.",
  };
}

function buildReviewerRunOptions(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  logging?: RunOptions["logging"];
}): Parameters<Sandbox["run"]>[0] {
  return {
    name: "reviewer",
    agent: codex("gpt-5.4", {
      effort: "high",
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),
    promptFile: "./.sandcastle/review-prompt.md",
    promptArgs: buildReviewPromptArgs({
      issue: input.issue,
      implementerCommits: input.implementerCommits,
    }),
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging: input.logging,
  };
}

export function buildExtractionPromptArgs(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
  retryFeedback?: string;
  phaseLogPaths?: PhaseLogPaths;
}): PromptArgs {
  return {
    ...buildIssuePromptArgs({ issue: input.issue }),
    IMPLEMENTER_COMMITS: formatCommits(input.implementerCommits),
    REVIEWER_COMMITS: formatCommits(input.reviewerCommits),
    DIFF_SUMMARY:
      "Summarize changed files and branch diff from the provided runner metadata and reviewer stdout. Do not run commands.",
    REVIEWER_STDOUT: input.reviewerStdout,
    LOG_PATHS: [
      `Implementer log: ${input.phaseLogPaths?.implementer ?? "stdout logging or not captured"}`,
      `Reviewer log: ${input.phaseLogPaths?.reviewer ?? "stdout logging or not captured"}`,
      `Extractor log: ${input.phaseLogPaths?.extractor ?? "current extraction attempt"}`,
    ].join("\n"),
    RETRY_FEEDBACK: input.retryFeedback ?? "No retry feedback.",
  };
}

function buildExtractorRunOptions(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
  retryFeedback?: string;
  logging?: RunOptions["logging"];
  phaseLogPaths?: PhaseLogPaths;
}): Parameters<Sandbox["run"]>[0] {
  return {
    name: "extractor",
    agent: codex("gpt-5.4", {
      effort: "high",
      env: {
        CODEX_HOME: "/home/agent/.codex",
      },
    }),
    promptFile: "./.sandcastle/extract-review-prompt.md",
    promptArgs: buildExtractionPromptArgs(input),
    maxIterations: 1,
    completionSignal: NORMAL_COMPLETION_SIGNAL,
    logging: input.logging,
  };
}

async function extractReviewResult(input: {
  sandbox: Pick<Sandbox, "run">;
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
  logging?: RunOptions["logging"];
  phaseLogPaths?: PhaseLogPaths;
}) {
  let retryFeedback: string | undefined;

  for (let attempt = 1; attempt <= 3; attempt += 1) {
    const extraction = await input.sandbox.run(
      buildExtractorRunOptions({
        issue: input.issue,
        implementerCommits: input.implementerCommits,
        reviewerCommits: input.reviewerCommits,
        reviewerStdout: input.reviewerStdout,
        retryFeedback,
        logging: input.logging,
        phaseLogPaths: input.phaseLogPaths,
      }),
    );

    try {
      const result = parseReviewResult(extraction.stdout);
      const errors = validateReviewResult(result);

      if (errors.length === 0) {
        return { result, attempts: attempt, logFilePath: extraction.logFilePath };
      }

      retryFeedback = `Attempt ${attempt} validation failed: ${errors.join("; ")}\nPrevious invalid output:\n${extraction.stdout}`;
    } catch (error) {
      retryFeedback = `Attempt ${attempt} extraction failed: ${
        error instanceof Error ? error.message : String(error)
      }\nPrevious invalid output:\n${extraction.stdout}`;
    }
  }

  return { result: undefined, attempts: 3, error: retryFeedback };
}

function finalizeReviewResult(input: {
  execFile: ExecFileString;
  issue: SelectedIssue;
  result: ReviewResult;
  artifactPaths: ReviewArtifactPaths;
}) {
  if (input.result.verdict === "approved") {
    input.execFile("git", ["push", "origin", input.issue.branch]);
    input.execFile("gh", [
      "issue",
      "comment",
      String(input.issue.number),
      "--body-file",
      input.artifactPaths.summaryMarkdown,
    ]);
    input.execFile("gh", [
      "issue",
      "close",
      String(input.issue.number),
      "--reason",
      "completed",
    ]);

    return {
      pushStatus: "pushed" as const,
      commentStatus: "posted" as const,
      closureStatus: "closed" as const,
    };
  }

  input.execFile("gh", [
    "issue",
    "comment",
    String(input.issue.number),
    "--body-file",
    input.artifactPaths.summaryMarkdown,
  ]);

  return {
    pushStatus: "not-attempted" as const,
    commentStatus: "posted" as const,
    closureStatus: "not-attempted" as const,
  };
}

function printTerminalSummary(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  result: ReviewResult;
  artifactPaths: ReviewArtifactPaths;
  phaseLogPaths?: PhaseLogPaths;
  pushStatus: string;
  commentStatus: string;
  closureStatus: string;
  stopReason: string;
}) {
  console.log("Sandcastle finalization summary:");
  console.log(`- selected issue: #${input.issue.number} ${input.issue.title}`);
  console.log(`- branch: ${input.issue.branch}`);
  console.log(`- implementer commits: ${formatCommits(input.implementerCommits) || "none"}`);
  console.log(`- reviewer commits: ${formatCommits(input.reviewerCommits) || "none"}`);
  console.log(`- checks: ${input.result.checksRun.join("; ") || "none reported"}`);
  console.log(
    `- skipped checks: ${input.result.skippedChecks.join("; ") || "none"}`,
  );
  console.log(
    `- artifact paths: ${input.artifactPaths.reviewResultJson}, ${input.artifactPaths.summaryMarkdown}, ${input.artifactPaths.verdictText}`,
  );
  console.log(
    `- log paths: implementer=${input.phaseLogPaths?.implementer ?? "stdout logging or not captured"}, reviewer=${input.phaseLogPaths?.reviewer ?? "stdout logging or not captured"}, extractor=${input.phaseLogPaths?.extractor ?? "stdout logging or not captured"}`,
  );
  console.log(`- push status: ${input.pushStatus}`);
  console.log(`- comment status: ${input.commentStatus}`);
  console.log(`- closure status: ${input.closureStatus}`);
  console.log(`- stop reason: ${input.stopReason}`);
}

export async function runRealMode(
  input: RunRealModeInput,
): Promise<RealModeResult> {
  const issues = input.listIssues ? input.listIssues() : listReadyIssues();
  const plannedIssues = input.planIssues
    ? await input.planIssues()
    : await planReadyIssues({
        githubToken: input.githubToken,
        logging: input.logging,
      });
  const issue = selectPlannedIssue(plannedIssues, issues);

  if (!issue) {
    const message =
      "No suitable ready-for-agent issue found; no sandbox was created.";
    console.log(message);
    return { status: "no-suitable-issue", message };
  }

  console.log(`Selected issue #${issue.number}: ${issue.title}`);
  console.log(`Using branch ${issue.branch}`);

  const createIssueSandbox = input.createIssueSandbox ?? createSandbox;
  const sandbox = await createIssueSandbox(
    buildIssueSandboxOptions({
      issue,
      githubToken: input.githubToken,
    }),
  );

  try {
    const implementer = await sandbox.run(
      buildImplementerRunOptions({
        issue,
        logging: input.logging,
      }),
    );

    if (implementer.commits.length === 0) {
      return {
        status: "no-implementer-commits",
        message:
          "Implementer produced no commits; stopping before review, extraction, push, comment, or closure.",
        issue,
        implementerCommits: [],
        implementerStdout: implementer.stdout,
      };
    }

    const reviewer = await sandbox.run(
      buildReviewerRunOptions({
        issue,
        implementerCommits: implementer.commits,
        logging: input.logging,
      }),
    );
    const phaseLogPaths: PhaseLogPaths = {
      implementer: implementer.logFilePath,
      reviewer: reviewer.logFilePath,
    };
    const extraction = await extractReviewResult({
      sandbox,
      issue,
      implementerCommits: implementer.commits,
      reviewerCommits: reviewer.commits,
      reviewerStdout: reviewer.stdout,
      logging: input.logging,
      phaseLogPaths,
    });

    if (!extraction.result) {
      const artifactPaths = writeExtractionFailureArtifacts({
        artifactRoot: input.artifactRoot,
        issueNumber: issue.number,
        error: extraction.error ?? "Unknown extraction failure.",
      });

      return {
        status: "extraction-failed",
        message:
          "Review extraction failed after three attempts; stopping before push, comment, or closure.",
        issue,
        implementerCommits: implementer.commits,
        implementerStdout: implementer.stdout,
        reviewerCommits: reviewer.commits,
        reviewerStdout: reviewer.stdout,
        phaseLogPaths,
        artifactPaths,
      };
    }

    phaseLogPaths.extractor = extraction.logFilePath;

    const artifactPaths = writeReviewArtifacts({
      artifactRoot: input.artifactRoot,
      issueNumber: issue.number,
      result: extraction.result,
      issue,
      implementerCommits: implementer.commits,
      reviewerCommits: reviewer.commits,
      phaseLogPaths,
    });
    const finalization = finalizeReviewResult({
      execFile:
        input.execFile ??
        ((command, args) => execFileSync(command, args, { encoding: "utf8" })),
      issue,
      result: extraction.result,
      artifactPaths,
    });
    const message = `Review extraction ${extraction.result.verdict} issue #${issue.number} after ${extraction.attempts} attempt(s); push=${finalization.pushStatus}; comment=${finalization.commentStatus}; closure=${finalization.closureStatus}.`;

    printTerminalSummary({
      issue,
      implementerCommits: implementer.commits,
      reviewerCommits: reviewer.commits,
      result: extraction.result,
      artifactPaths,
      phaseLogPaths,
      ...finalization,
      stopReason: message,
    });

    return {
      status: extraction.result.verdict,
      message,
      issue,
      implementerCommits: implementer.commits,
      implementerStdout: implementer.stdout,
      reviewerCommits: reviewer.commits,
      reviewerStdout: reviewer.stdout,
      reviewResult: extraction.result,
      artifactPaths,
      phaseLogPaths,
      ...finalization,
    };
  } finally {
    await sandbox.close();
  }
}

export async function runFixtureBackedValidation(input: {
  artifactRoot: string;
}): Promise<FixtureBackedValidationResult> {
  const commands: string[][] = [];
  const phaseNames: string[] = [];
  const sandboxBranches: string[] = [];

  const noSuitableIssue = await runRealMode({
    githubToken: "fixture-gh-token",
    planIssues: async () => [
      {
        number: 6,
        title: "Blocked fixture issue",
        branch: "sandcastle/issue-6",
      },
    ],
    listIssues: () => [
      {
        number: 6,
        title: "Blocked fixture issue",
        body: "This issue must be skipped.",
        labels: [{ name: "ready-for-agent" }, { name: "blocked" }],
        comments: [],
      },
    ],
    createIssueSandbox: async (options) => {
      sandboxBranches.push(options.branch);
      throw new Error("Fixture validation should not create a sandbox.");
    },
  });

  const approvedIssue = await runRealMode({
    githubToken: "fixture-gh-token",
    artifactRoot: input.artifactRoot,
    execFile: (command, args) => {
      commands.push([command, ...args]);
      return "";
    },
    planIssues: async () => [
      {
        number: 7,
        title: "Fixture backed validation",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 8,
        title: "Blocked higher issue",
        body: "This issue must be skipped.",
        labels: [{ name: "ready-for-agent" }, { name: "blocked" }],
        comments: [],
      },
      {
        number: 7,
        title: "Fixture backed validation",
        body: "Validate the sequential reviewer orchestration with fixtures.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async (options) => {
      sandboxBranches.push(options.branch);
      return {
        run: async (runOptions) => {
          phaseNames.push(String(runOptions.name));

          if (runOptions.name === "implementer") {
            return {
              iterations: [],
              stdout: "Fixture implementer committed the validation slice.",
              commits: [{ sha: "abc1234", message: "Fixture implementation" }],
            };
          }

          if (runOptions.name === "reviewer") {
            return {
              iterations: [],
              stdout:
                "Fixture reviewer approved the branch. Checks run: npm run test:sandcastle. Artifact policy satisfied.",
              commits: [{ sha: "def5678", message: "Fixture review repair" }],
            };
          }

          return {
            iterations: [],
            stdout: `<review_result>{
              "verdict": "approved",
              "summary": "Fixture-backed validation satisfied the sequential reviewer orchestration path.",
              "checksRun": ["npm run test:sandcastle"],
              "skippedChecks": [],
              "blockers": [],
              "prdNotes": ["Fixture path avoids live GitHub issue selection and mutation."],
              "artifactPolicy": "Satisfied: only source-like test artifacts under the supplied artifact root were written.",
              "remoteBranchReady": true,
              "issueComment": "Approved fixture-backed validation."
            }</review_result>`,
            commits: [],
          };
        },
        close: async () => ({}),
      };
    },
  });

  return {
    noSuitableIssue,
    approvedIssue,
    commands,
    phaseNames,
    sandboxBranches,
  };
}

export function buildRunOptions(input: BuildRunOptionsInput): RunOptions {
  return {
    name: input.cli.isSmoke ? "smoke" : "worker",

    sandbox: docker(buildDockerOptions(input.githubToken)),

    agent: codex("gpt-5.4"),

    promptFile: input.cli.isSmoke
      ? "./.sandcastle/prompt.smoke.md"
      : "./.sandcastle/implement-prompt.md",

    maxIterations: input.cli.iterations,

    branchStrategy: { type: "merge-to-head" },

    copyToWorktree: [],

    completionSignal: input.cli.isSmoke
      ? SMOKE_COMPLETION_SIGNAL
      : NORMAL_COMPLETION_SIGNAL,

    logging: input.cli.useStdoutLogging ? { type: "stdout" } : undefined,

    hooks: {
      sandbox: {
        onSandboxReady: [
          {
            command: codexAuthSetupCommand(input.cli.isSmoke),
          },
        ],
      },
    },
  };
}

export async function main(args = process.argv.slice(2)) {
  const options = parseCliOptions(args);
  const runLock = acquireRunLock();

  try {
    ensureDockerImage();

    const GH_TOKEN = getGitHubToken();

    if (!options.isSmoke) {
      await runRealMode({
        githubToken: GH_TOKEN,
        logging: options.useStdoutLogging ? { type: "stdout" } : undefined,
      });
      return;
    }

    await run(
      buildRunOptions({
        cli: options,
        githubToken: GH_TOKEN,
      }),
    );
  } finally {
    runLock.release();
  }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await main();
}
