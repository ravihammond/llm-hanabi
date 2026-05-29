import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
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

function isParentPlanningIssue(issue: GitHubIssue) {
  const title = issue.title.toLowerCase();

  if (!/(parent|prd|planning)/.test(title)) {
    return false;
  }

  return /(^|\s)#\d+\b/.test(issue.body);
}

export function selectReadyIssue(
  issues: readonly GitHubIssue[],
): SelectedIssue | undefined {
  const selected = [...issues]
    .sort((left, right) => left.number - right.number)
    .find((issue) => !isBlockedIssue(issue) && !isParentPlanningIssue(issue));

  if (!selected) {
    return undefined;
  }

  return {
    number: selected.number,
    title: selected.title,
    body: selected.body,
    comments: selected.comments.map((comment) => comment.body),
    branch: `sandcastle/issue-${selected.number}`,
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
}

export interface RunRealModeInput {
  githubToken: string;
  artifactRoot?: string;
  listIssues?: () => GitHubIssue[];
  createIssueSandbox?: (
    options: CreateSandboxOptions,
  ) => Promise<Pick<Sandbox, "close" | "run">>;
}

export interface ReviewArtifactPaths {
  reviewResultJson: string;
  summaryMarkdown: string;
  verdictText: string;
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
    `# Review Result\n\n${input.result.summary}\n\n## Issue Comment\n\n${input.result.issueComment}\n`,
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
  };
}

export function buildExtractionPromptArgs(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
  retryFeedback?: string;
}): PromptArgs {
  return {
    ...buildIssuePromptArgs({ issue: input.issue }),
    IMPLEMENTER_COMMITS: formatCommits(input.implementerCommits),
    REVIEWER_COMMITS: formatCommits(input.reviewerCommits),
    DIFF_SUMMARY:
      "Summarize changed files and branch diff from the provided runner metadata and reviewer stdout. Do not run commands.",
    REVIEWER_STDOUT: input.reviewerStdout,
    LOG_PATHS:
      "Runner log paths are not available in this local v1 slice unless supplied by later finalization.",
    RETRY_FEEDBACK: input.retryFeedback ?? "No retry feedback.",
  };
}

function buildExtractorRunOptions(input: {
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
  retryFeedback?: string;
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
  };
}

async function extractReviewResult(input: {
  sandbox: Pick<Sandbox, "run">;
  issue: SelectedIssue;
  implementerCommits: readonly { sha: string; message?: string }[];
  reviewerCommits: readonly { sha: string; message?: string }[];
  reviewerStdout: string;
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
      }),
    );

    try {
      const result = parseReviewResult(extraction.stdout);
      const errors = validateReviewResult(result);

      if (errors.length === 0) {
        return { result, attempts: attempt };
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

export async function runRealMode(
  input: RunRealModeInput,
): Promise<RealModeResult> {
  const issues = input.listIssues ? input.listIssues() : listReadyIssues();
  const issue = selectReadyIssue(issues);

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
    const implementer = await sandbox.run(buildImplementerRunOptions({ issue }));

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
      }),
    );
    const extraction = await extractReviewResult({
      sandbox,
      issue,
      implementerCommits: implementer.commits,
      reviewerCommits: reviewer.commits,
      reviewerStdout: reviewer.stdout,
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
        artifactPaths,
      };
    }

    const artifactPaths = writeReviewArtifacts({
      artifactRoot: input.artifactRoot,
      issueNumber: issue.number,
      result: extraction.result,
    });

    return {
      status: extraction.result.verdict,
      message: `Review extraction ${extraction.result.verdict} issue #${issue.number} after ${extraction.attempts} attempt(s).`,
      issue,
      implementerCommits: implementer.commits,
      implementerStdout: implementer.stdout,
      reviewerCommits: reviewer.commits,
      reviewerStdout: reviewer.stdout,
      reviewResult: extraction.result,
      artifactPaths,
    };
  } finally {
    await sandbox.close();
  }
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

  ensureDockerImage();

  const GH_TOKEN = getGitHubToken();

  if (!options.isSmoke) {
    await runRealMode({ githubToken: GH_TOKEN });
    return;
  }

  await run(
    buildRunOptions({
      cli: options,
      githubToken: GH_TOKEN,
    }),
  );
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  await main();
}
