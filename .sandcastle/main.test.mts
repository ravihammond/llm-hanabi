import assert from "node:assert/strict";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import {
  buildDockerOptions,
  buildIssueSandboxOptions,
  buildIssuePromptArgs,
  buildReviewPromptArgs,
  buildRunOptions,
  listReadyIssues,
  parseCliOptions,
  runRealMode,
  selectReadyIssue,
} from "./main.mts";

test("smoke mode defaults to one iteration and supports stdout logging", () => {
  assert.deepEqual(parseCliOptions(["--smoke", "--stdout"]), {
    isSmoke: true,
    iterations: 1,
    useStdoutLogging: true,
  });
});

test("iterations must be a positive integer", () => {
  assert.equal(parseCliOptions(["--iterations", "3"]).iterations, 3);
  assert.throws(
    () => parseCliOptions(["--iterations", "0"]),
    /Expected a positive integer/,
  );
  assert.throws(
    () => parseCliOptions(["--iterations=abc"]),
    /Expected a positive integer/,
  );
  assert.throws(
    () => parseCliOptions(["--iterations=3abc"]),
    /Expected a positive integer/,
  );
});

test("real mode selects the lowest-numbered suitable ready issue", () => {
  const selected = selectReadyIssue([
    {
      number: 12,
      title: "Parent PRD: Sandcastle rollout",
      body: "Planning issue with implementation children\n- #14\n- #15",
      labels: [{ name: "ready-for-agent" }],
      comments: [],
    },
    {
      number: 9,
      title: "Blocked runner setup",
      body: "Cannot start yet.",
      labels: [{ name: "ready-for-agent" }, { name: "blocked" }],
      comments: [],
    },
    {
      number: 7,
      title: "Wire ready issue selection",
      body: "Implement the deterministic selection slice.",
      labels: [{ name: "ready-for-agent" }],
      comments: [{ body: "Use the linked PRD as read-only context." }],
    },
  ]);

  assert.deepEqual(selected, {
    number: 7,
    title: "Wire ready issue selection",
    body: "Implement the deterministic selection slice.",
    comments: ["Use the linked PRD as read-only context."],
    branch: "sandcastle/issue-7",
  });
});

test("real issue sandbox options use the deterministic branch and real setup", () => {
  const options = buildIssueSandboxOptions({
    issue: {
      number: 7,
      title: "Wire ready issue selection",
      body: "Implement the deterministic selection slice.",
      comments: [],
      branch: "sandcastle/issue-7",
    },
    githubToken: "gh-test-token",
  });

  assert.equal(options.branch, "sandcastle/issue-7");
  assert.deepEqual(options.copyToWorktree, []);
  assert.equal("branchStrategy" in options, false);
  assert.match(JSON.stringify(options), /"GH_TOKEN":"gh-test-token"/);

  const setupCommand =
    options.hooks?.sandbox?.onSandboxReady?.[0]?.command ?? "";
  assert.match(setupCommand, /uv sync --locked/);
});

test("ready issue listing queries open GitHub issues by ready-for-agent label", () => {
  const commands: string[][] = [];
  const issues = listReadyIssues((command, args) => {
    commands.push([command, ...args]);
    return JSON.stringify([
      {
        number: 7,
        title: "Wire ready issue selection",
        body: "Body",
        labels: [{ name: "ready-for-agent" }],
        comments: [{ body: "Comment" }],
      },
    ]);
  });

  assert.deepEqual(issues.map((issue) => issue.number), [7]);
  assert.deepEqual(commands, [
    [
      "gh",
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
    ],
  ]);
});

test("real mode stops before sandbox creation when no suitable issue exists", async () => {
  const createdBranches: string[] = [];
  const result = await runRealMode({
    githubToken: "gh-test-token",
    listIssues: () => [
      {
        number: 9,
        title: "Blocked runner setup",
        body: "Cannot start yet.",
        labels: [{ name: "ready-for-agent" }, { name: "blocked" }],
        comments: [],
      },
    ],
    createIssueSandbox: async (options) => {
      createdBranches.push(options.branch);
      return { close: async () => ({}) };
    },
  });

  assert.equal(result.status, "no-suitable-issue");
  assert.match(result.message, /No suitable ready-for-agent issue found/);
  assert.deepEqual(createdBranches, []);
});

test("real mode runs a dedicated implementer phase for the selected issue", async () => {
  const createdBranches: string[] = [];
  const implementRuns: unknown[] = [];
  let closed = false;

  const result = await runRealMode({
    githubToken: "gh-test-token",
    listIssues: () => [
      {
        number: 7,
        title: "Wire ready issue selection",
        body: "Implement the deterministic selection slice.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async (options) => {
      createdBranches.push(options.branch);
      return {
        run: async (runOptions) => {
          implementRuns.push(runOptions);
          return {
            iterations: [],
            stdout: "No implementation commits were made.",
            commits: [],
          };
        },
        close: async () => {
          closed = true;
          return {};
        },
      };
    },
  });

  assert.equal(result.status, "no-implementer-commits");
  assert.equal(result.issue?.branch, "sandcastle/issue-7");
  assert.deepEqual(createdBranches, ["sandcastle/issue-7"]);
  assert.equal(implementRuns.length, 1);
  assert.match(JSON.stringify(implementRuns[0]), /"name":"implementer"/);
  assert.match(
    JSON.stringify(implementRuns[0]),
    /"promptFile":"\.\/\.sandcastle\/implement-prompt\.md"/,
  );
  assert.match(JSON.stringify(implementRuns[0]), /"ISSUE_NUMBER":"7"/);
  assert.match(JSON.stringify(implementRuns[0]), /"ISSUE_BRANCH":"sandcastle\/issue-7"/);
  assert.match(JSON.stringify(implementRuns[0]), /"CODEX_HOME":"\/home\/agent\/\.codex"/);
  assert.equal(closed, true);
});

test("real mode runs a fresh reviewer phase after implementer commits", async () => {
  const phaseRuns: unknown[] = [];
  let closed = false;

  const result = await runRealMode({
    githubToken: "gh-test-token",
    listIssues: () => [
      {
        number: 7,
        title: "Wire ready issue selection",
        body: "Implement the deterministic selection slice.",
        labels: [{ name: "ready-for-agent" }],
        comments: [{ body: "Review the linked PRD as context only." }],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        phaseRuns.push(runOptions);

        if (phaseRuns.length === 1) {
          return {
            iterations: [],
            stdout: "Implemented the selected issue.",
            commits: [{ sha: "abc1234", message: "Wire selection" }],
          };
        }

        return {
          iterations: [],
          stdout: "Reviewer accepted the implementation.",
          commits: [],
        };
      },
      close: async () => {
        closed = true;
        return {};
      },
    }),
  });

  assert.equal(result.status, "reviewed");
  assert.equal(result.issue?.branch, "sandcastle/issue-7");
  assert.equal(phaseRuns.length, 2);
  assert.match(JSON.stringify(phaseRuns[0]), /"name":"implementer"/);
  assert.match(JSON.stringify(phaseRuns[1]), /"name":"reviewer"/);
  assert.match(
    JSON.stringify(phaseRuns[1]),
    /"promptFile":"\.\/\.sandcastle\/review-prompt\.md"/,
  );
  assert.match(JSON.stringify(phaseRuns[1]), /"ISSUE_NUMBER":"7"/);
  assert.match(JSON.stringify(phaseRuns[1]), /"ISSUE_BRANCH":"sandcastle\/issue-7"/);
  assert.match(JSON.stringify(phaseRuns[1]), /"IMPLEMENTER_COMMITS":/);
  assert.match(JSON.stringify(phaseRuns[1]), /abc1234/);
  assert.match(JSON.stringify(phaseRuns[1]), /"CODEX_HOME":"\/home\/agent\/\.codex"/);
  assert.equal(result.implementerCommits?.length, 1);
  assert.deepEqual(result.reviewerCommits, []);
  assert.equal(result.reviewerStdout, "Reviewer accepted the implementation.");
  assert.equal(closed, true);
});

test("issue prompt args include selected issue metadata and linked local context", () => {
  const tempDir = mkdtempSync(join(tmpdir(), "sandcastle-context-"));
  const contextFile = join(tempDir, "PRD.md");
  writeFileSync(contextFile, "# Context\n\nRead-only PRD context.\n");

  const args = buildIssuePromptArgs({
    issue: {
      number: 7,
      title: "Wire ready issue selection",
      body: `Parent: \`${contextFile}\``,
      comments: ["Comment body"],
      branch: "sandcastle/issue-7",
    },
  });

  assert.equal(args.ISSUE_NUMBER, "7");
  assert.equal(args.ISSUE_TITLE, "Wire ready issue selection");
  assert.equal(args.ISSUE_BRANCH, "sandcastle/issue-7");
  assert.equal(args.ISSUE_COMMENTS, "Comment body");
  assert.match(args.LINKED_CONTEXT, /Read-only PRD context/);
});

test("review prompt args include issue metadata, implementer commits, and diff context", () => {
  const args = buildReviewPromptArgs({
    issue: {
      number: 7,
      title: "Wire ready issue selection",
      body: "Implement the deterministic selection slice.",
      comments: ["Use the linked PRD as read-only context."],
      branch: "sandcastle/issue-7",
    },
    implementerCommits: [{ sha: "abc1234", message: "Wire selection" }],
  });

  assert.equal(args.ISSUE_NUMBER, "7");
  assert.equal(args.ISSUE_TITLE, "Wire ready issue selection");
  assert.equal(args.ISSUE_BRANCH, "sandcastle/issue-7");
  assert.match(args.IMPLEMENTER_COMMITS, /abc1234 Wire selection/);
  assert.match(args.DIFF_CONTEXT, /branch diff/);
});

test("review prompt binds scope, repair authority, verification, and artifact policy", () => {
  const prompt = readFileSync(".sandcastle/review-prompt.md", "utf8");

  for (const expected of [
    "{{ISSUE_NUMBER}}",
    "{{ISSUE_TITLE}}",
    "{{ISSUE_BODY}}",
    "{{ISSUE_COMMENTS}}",
    "{{ISSUE_BRANCH}}",
    "{{LINKED_CONTEXT}}",
    "{{IMPLEMENTER_COMMITS}}",
    "{{DIFF_CONTEXT}}",
    "fresh separate Codex reviewer",
    "selected issue remains the binding scope",
    "Do not push branches.",
    "Do not post GitHub comments.",
    "Do not close GitHub issues.",
    "Do not edit labels.",
    "Allowed constrained repairs",
    "correctness fixes",
    "test additions or repairs",
    "verification-failure fixes",
    "flakiness tightening",
    "Do not expand ticket scope.",
    "cheap syntax/import sanity check",
    "focused changed-area tests",
    "broader non-JAX or JAX/full-suite escalation",
    "Do not run long training or evaluation jobs.",
    "Do not run W&B-backed commands.",
    "Inspect committed and uncommitted changes for disallowed artifacts.",
    "findings, changes, checks run, skipped checks, blockers, PRD notes, and artifact policy",
    "Preserve `.sandcastle/CODING_STANDARDS.md` unchanged.",
  ]) {
    assert.match(prompt, new RegExp(expected.replaceAll("/", "\\/")));
  }
});

test("smoke run options use the read-only smoke path and sandbox env", () => {
  const options = buildRunOptions({
    cli: parseCliOptions(["--smoke", "--stdout", "--iterations", "3"]),
    githubToken: "gh-test-token",
  });

  assert.equal(options.name, "smoke");
  assert.equal(options.promptFile, "./.sandcastle/prompt.smoke.md");
  assert.equal(options.maxIterations, 3);
  assert.deepEqual(options.copyToWorktree, []);
  assert.equal(options.logging?.type, "stdout");
  assert.equal(options.completionSignal, "__SANDCASTLE_SMOKE_DO_NOT_STOP__");

  assert.match(JSON.stringify(options), /"GH_TOKEN":"gh-test-token"/);
  assert.match(JSON.stringify(options), /"CODEX_HOME":"\/home\/agent\/.codex"/);
  assert.match(JSON.stringify(options), /"JAX_PLATFORMS":"cpu"/);
  assert.match(JSON.stringify(options), /"MUJOCO_GL":"osmesa"/);
  assert.match(JSON.stringify(options), /"PYGAME_HIDE_SUPPORT_PROMPT":"1"/);
  assert.match(JSON.stringify(options), /"WANDB_MODE":"disabled"/);

  const dockerOptions = buildDockerOptions("gh-test-token");
  assert.deepEqual(dockerOptions.mounts, [
    {
      hostPath: "~/.codex-shared",
      sandboxPath: "/home/agent/.codex-host",
      readonly: true,
    },
  ]);

  const setupCommand =
    options.hooks?.sandbox?.onSandboxReady?.[0]?.command ?? "";
  assert.match(setupCommand, /auth\.json config\.toml AGENTS\.md rules/);
  assert.doesNotMatch(setupCommand, /uv sync --locked/);
});

test("sandbox and agent env keys do not overlap", () => {
  const options = buildRunOptions({
    cli: parseCliOptions(["--smoke"]),
    githubToken: "gh-test-token",
  });

  const sandboxEnv = Object.keys(options.sandbox.env ?? {});
  const agentEnv = Object.keys(options.agent.env ?? {});
  const overlapping = sandboxEnv.filter((key) => agentEnv.includes(key));

  assert.deepEqual(overlapping, []);
});

test("smoke prompt verifies auth, clean repo state, and only writes to tmp", () => {
  const prompt = readFileSync(".sandcastle/prompt.smoke.md", "utf8");

  for (const expected of [
    "Do not modify repository files.",
    "Run `pwd`.",
    "Run `git status --short`.",
    "CODEX_HOME=/home/agent/.codex codex login status",
    "gh auth status",
    "/tmp/sandcastle-smoke-test.txt",
    "Do not output the normal completion signal.",
  ]) {
    assert.match(prompt, new RegExp(expected.replaceAll("/", "\\/")));
  }
});

test("implement prompt binds scope, TDD, verification, and agent restrictions", () => {
  const prompt = readFileSync(".sandcastle/implement-prompt.md", "utf8");

  for (const expected of [
    "{{ISSUE_NUMBER}}",
    "{{ISSUE_TITLE}}",
    "{{ISSUE_BODY}}",
    "{{ISSUE_COMMENTS}}",
    "{{ISSUE_BRANCH}}",
    "{{LINKED_CONTEXT}}",
    "selected issue is the binding scope",
    "Do not push branches.",
    "Do not post GitHub comments.",
    "Do not close GitHub issues.",
    "Do not edit labels.",
    "Write and run one failing behavior test first",
    "Implement the smallest correct change",
    "Do not write all tests first",
    "Prefer public-interface and integration-style tests",
    "Avoid mocking internals",
    "Refactor only while tests are green",
    "Do not run long training or evaluation jobs.",
    "Do not commit generated artifacts",
    "Preserve `.sandcastle/CODING_STANDARDS.md` unchanged.",
  ]) {
    assert.match(prompt, new RegExp(expected.replaceAll("/", "\\/")));
  }
});

test("sandcastle gitignore excludes local runtime artifacts", () => {
  const gitignore = readFileSync(".sandcastle/.gitignore", "utf8");

  for (const expected of [".env", "logs/", "worktrees/", "artifacts/"]) {
    assert.match(gitignore, new RegExp(`^${expected}$`, "m"));
  }
});

test("dockerfile provides the CPU-only Sandcastle runtime baseline", () => {
  const dockerfile = readFileSync(".sandcastle/Dockerfile", "utf8");

  assert.match(dockerfile, /^FROM ghcr\.io\/astral-sh\/uv:.* AS uv/m);
  assert.match(dockerfile, /^FROM node:22-bookworm/m);
  assert.match(dockerfile, /apt-get install -y/);
  assert.match(dockerfile, /\bgh\b/);
  assert.match(dockerfile, /npm install -g @openai\/codex/);
  assert.match(dockerfile, /COPY --from=uv \/uv \/uvx \/bin\//);
  assert.match(dockerfile, /uv python install 3\.11/);
  assert.match(dockerfile, /libosmesa6/);
  assert.match(dockerfile, /libgl1/);
  assert.match(dockerfile, /groupdel node/);
  assert.match(dockerfile, /useradd/);
  assert.match(dockerfile, /\/home\/agent\/\.codex/);
  assert.match(dockerfile, /\/home\/agent\/\.config/);
});
