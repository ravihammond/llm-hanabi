import assert from "node:assert/strict";
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";

import {
  acquireRunLock,
  buildDockerOptions,
  buildIssueSandboxOptions,
  buildIssuePromptArgs,
  buildPlannerRunOptions,
  buildReviewPromptArgs,
  buildRunOptions,
  listReadyIssues,
  parsePlanResult,
  parseReviewResult,
  parseCliOptions,
  runFixtureBackedValidation,
  runRealMode,
  selectPlannedIssue,
  validateReviewResult,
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

test("real mode selects the first issue returned by the planner", () => {
  const selected = selectPlannedIssue(
    [
      {
        number: 7,
        title: "Wire ready issue selection",
        branch: "sandcastle/issue-7",
      },
    ],
    [
      {
        number: 6,
        title: "PRD: Count-only constrained RL",
        body: "A PRD can be ready-for-agent as parent context but is not directly implementable.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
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
    ],
  );

  assert.deepEqual(selected, {
    number: 7,
    title: "Wire ready issue selection",
    body: "Implement the deterministic selection slice.",
    comments: ["Use the linked PRD as read-only context."],
    branch: "sandcastle/issue-7",
  });
});

test("planner output is parsed from Matt-style plan tags", () => {
  assert.deepEqual(
    parsePlanResult(`<plan>
{"issues": [{"number": 7, "title": "Add classifier", "branch": "sandcastle/issue-7"}]}
</plan>`),
    {
      issues: [
        {
          number: 7,
          title: "Add classifier",
          branch: "sandcastle/issue-7",
        },
      ],
    },
  );
});

test("planner prompt carries Matt's PRD and ready-issue selection rules", () => {
  const prompt = readFileSync(".sandcastle/plan-prompt.md", "utf8");

  assert.match(
    prompt,
    /gh issue list --state open --label ready-for-agent --limit 100/,
  );
  assert.match(
    prompt,
    /If the issue appears to be a PRD and it has implementation issues which link to it, the PRD cannot be worked on\./,
  );
  assert.match(prompt, /<plan>/);
});

test("planner uses lightweight Matt-style setup without repo dependency sync", () => {
  const options = buildPlannerRunOptions({
    githubToken: "gh-test-token",
    logging: { type: "stdout" },
  });

  assert.equal(options.name, "Planner");
  assert.equal(options.promptFile, "./.sandcastle/plan-prompt.md");
  assert.equal(options.maxIterations, 1);
  assert.equal(options.logging?.type, "stdout");
  assert.match(JSON.stringify(options), /"GH_TOKEN":"gh-test-token"/);

  const setupCommand =
    options.hooks?.sandbox?.onSandboxReady?.[0]?.command ?? "";
  assert.match(setupCommand, /auth\.json config\.toml AGENTS\.md rules/);
  assert.doesNotMatch(setupCommand, /uv sync --locked/);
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
    execFile: () => "",
    planIssues: async () => [],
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
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Wire ready issue selection",
        branch: "sandcastle/issue-7",
      },
    ],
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

test("real mode forwards stdout logging to sandbox phases when requested", async () => {
  const phaseRuns: unknown[] = [];

  await runRealMode({
    githubToken: "gh-test-token",
    logging: { type: "stdout" },
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Wire stdout logging",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Wire stdout logging",
        body: "Forward stdout logging through the real-mode phases.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        phaseRuns.push(runOptions);

        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented stdout logging.",
            commits: [{ sha: "abc1234", message: "Implement stdout logging" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Reviewer approved stdout logging.",
            commits: [],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "Stdout logging was forwarded across all real-mode phases.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": [],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved stdout logging slice."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  assert.equal(phaseRuns.length, 3);
  assert.match(JSON.stringify(phaseRuns[0]), /"logging":\{"type":"stdout"\}/);
  assert.match(JSON.stringify(phaseRuns[1]), /"logging":\{"type":"stdout"\}/);
  assert.match(JSON.stringify(phaseRuns[2]), /"logging":\{"type":"stdout"\}/);
});

test("real mode runs a fresh reviewer phase after implementer commits", async () => {
  const phaseRuns: unknown[] = [];
  let closed = false;

  const result = await runRealMode({
    githubToken: "gh-test-token",
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Wire ready issue selection",
        branch: "sandcastle/issue-7",
      },
    ],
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

        if (phaseRuns.length === 2) {
          return {
            iterations: [],
            stdout: "Reviewer accepted the implementation.",
            commits: [],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "Reviewer accepted the implementation.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": [],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => {
        closed = true;
        return {};
      },
    }),
  });

  assert.equal(result.status, "approved");
  assert.equal(result.issue?.branch, "sandcastle/issue-7");
  assert.equal(phaseRuns.length, 3);
  assert.match(JSON.stringify(phaseRuns[0]), /"name":"implementer"/);
  assert.match(JSON.stringify(phaseRuns[1]), /"name":"reviewer"/);
  assert.match(JSON.stringify(phaseRuns[2]), /"name":"extractor"/);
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

test("real mode extracts a valid review result and writes local artifacts", async () => {
  const phaseNames: string[] = [];
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-artifacts-"));

  const result = await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot,
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Extract review result",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Extract review result",
        body: "Implement the extraction slice.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        phaseNames.push(String(runOptions.name));

        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented extraction.",
            commits: [{ sha: "abc1234", message: "Implement extraction" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout:
              "Approved. Checks run: npm run test:sandcastle. Artifact policy satisfied.",
            commits: [{ sha: "def5678", message: "Tighten review checks" }],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "Implementation satisfies the selected issue.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": ["PRD scope satisfied."],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved extraction slice."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  assert.equal(result.status, "approved");
  assert.deepEqual(phaseNames, ["implementer", "reviewer", "extractor"]);
  assert.equal(result.reviewResult?.verdict, "approved");

  const issueArtifactDir = join(artifactRoot, "issue-7");
  assert.equal(existsSync(join(issueArtifactDir, "review_result.json")), true);
  assert.equal(readFileSync(join(issueArtifactDir, "verdict.txt"), "utf8"), "approved\n");
  assert.match(
    readFileSync(join(issueArtifactDir, "summary.md"), "utf8"),
    /Implementation satisfies the selected issue/,
  );
});

test("real mode records phase log paths in the summary artifact when available", async () => {
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-artifacts-"));

  await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot,
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Record phase log paths",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Record phase log paths",
        body: "Include implementer, reviewer, and extractor log paths in the summary.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented logging summary.",
            commits: [{ sha: "abc1234", message: "Implement logging summary" }],
            logFilePath: "/tmp/sandcastle-implementer.log",
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Reviewer approved logging summary.",
            commits: [],
            logFilePath: "/tmp/sandcastle-reviewer.log",
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "The runner captured phase log paths.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": [],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved logging summary slice."
          }</review_result>`,
          commits: [],
          logFilePath: "/tmp/sandcastle-extractor.log",
        };
      },
      close: async () => ({}),
    }),
  });

  const summary = readFileSync(
    join(artifactRoot, "issue-7", "summary.md"),
    "utf8",
  );

  assert.match(summary, /Implementer log: `\/tmp\/sandcastle-implementer\.log`/);
  assert.match(summary, /Reviewer log: `\/tmp\/sandcastle-reviewer\.log`/);
  assert.match(summary, /Extractor log: `\/tmp\/sandcastle-extractor\.log`/);
});

test("run lock rejects overlapping sandcastle invocations and allows reuse after release", () => {
  const repoRoot = mkdtempSync(join(tmpdir(), "sandcastle-lock-"));
  const first = acquireRunLock(repoRoot);

  assert.throws(
    () => acquireRunLock(repoRoot),
    /Another Sandcastle run is already active/,
  );

  first.release();

  const second = acquireRunLock(repoRoot);
  second.release();
});

test("run lock fails closed when an existing lock owner cannot be determined", () => {
  const repoRoot = mkdtempSync(join(tmpdir(), "sandcastle-lock-"));
  mkdirSync(join(repoRoot, ".sandcastle"));
  writeFileSync(join(repoRoot, ".sandcastle", "run.lock"), "not-json\n");

  assert.throws(
    () => acquireRunLock(repoRoot),
    /Run lock exists but its owner could not be determined/,
  );
});

test("approved review results are finalized by pushing, commenting, and closing", async () => {
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-artifacts-"));
  const commands: string[][] = [];

  const result = await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot,
    execFile: (command, args) => {
      commands.push([command, ...args]);
      return "";
    },
    planIssues: async () => [
      {
        number: 7,
        title: "Finalize approved issue",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Finalize approved issue",
        body: "Finalize approved structured review results.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented finalization.",
            commits: [{ sha: "abc1234", message: "Implement finalization" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Approved. Checks run: npm run test:sandcastle.",
            commits: [{ sha: "def5678", message: "Tighten finalization" }],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "Implementation satisfies the selected issue.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": ["PRD scope satisfied."],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved finalization slice."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  const summaryPath = join(artifactRoot, "issue-7", "summary.md");

  assert.equal(result.status, "approved");
  assert.deepEqual(commands, [
    ["git", "push", "origin", "sandcastle/issue-7"],
    ["gh", "issue", "comment", "7", "--body-file", summaryPath],
    ["gh", "issue", "close", "7", "--reason", "completed"],
  ]);
  assert.equal(result.pushStatus, "pushed");
  assert.equal(result.commentStatus, "posted");
  assert.equal(result.closureStatus, "closed");
  assert.match(readFileSync(summaryPath, "utf8"), /Remote branch: `sandcastle\/issue-7`/);
  assert.match(readFileSync(summaryPath, "utf8"), /abc1234 Implement finalization/);
  assert.match(readFileSync(summaryPath, "utf8"), /def5678 Tighten finalization/);
  assert.match(readFileSync(summaryPath, "utf8"), /npm run test:sandcastle/);
  assert.match(readFileSync(summaryPath, "utf8"), /Satisfied: no generated artifacts committed/);
  assert.match(result.message, /push=pushed/);
  assert.match(result.message, /closure=closed/);
});

test("blocked review results post the summary without pushing or closing", async () => {
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-artifacts-"));
  const commands: string[][] = [];

  const result = await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot,
    execFile: (command, args) => {
      commands.push([command, ...args]);
      return "";
    },
    planIssues: async () => [
      {
        number: 7,
        title: "Finalize blocked issue",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Finalize blocked issue",
        body: "Finalize blocked structured review results.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented finalization.",
            commits: [{ sha: "abc1234", message: "Implement finalization" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Blocked. Checks run: npm run test:sandcastle.",
            commits: [],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "blocked",
            "summary": "Implementation is blocked by a verification failure.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": ["Focused tests fail."],
            "prdNotes": ["PRD scope not yet satisfied."],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": false,
            "issueComment": "Blocked: focused tests fail."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  const summaryPath = join(artifactRoot, "issue-7", "summary.md");

  assert.equal(result.status, "blocked");
  assert.deepEqual(commands, [
    ["gh", "issue", "comment", "7", "--body-file", summaryPath],
  ]);
  assert.equal(result.pushStatus, "not-attempted");
  assert.equal(result.commentStatus, "posted");
  assert.equal(result.closureStatus, "not-attempted");
  assert.match(readFileSync(summaryPath, "utf8"), /Blocked: focused tests fail/);
  assert.match(result.message, /push=not-attempted/);
  assert.match(result.message, /closure=not-attempted/);
});

test("review extraction retries invalid output with validation feedback", async () => {
  const extractionPromptArgs: unknown[] = [];

  const result = await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot: mkdtempSync(join(tmpdir(), "sandcastle-artifacts-")),
    execFile: () => "",
    planIssues: async () => [
      {
        number: 7,
        title: "Retry review extraction",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Retry review extraction",
        body: "Retry invalid extractor output.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented extraction retry.",
            commits: [{ sha: "abc1234", message: "Implement extraction retry" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Reviewer found the branch ready.",
            commits: [],
          };
        }

        extractionPromptArgs.push(runOptions.promptArgs);

        if (extractionPromptArgs.length === 1) {
          return {
            iterations: [],
            stdout: `<review_result>{
              "verdict": "approved",
              "summary": "Missing required approval details.",
              "checksRun": [],
              "skippedChecks": [],
              "blockers": [],
              "prdNotes": [],
              "artifactPolicy": "",
              "remoteBranchReady": false,
              "issueComment": ""
            }</review_result>`,
            commits: [],
          };
        }

        return {
          iterations: [],
          stdout: `<review_result>{
            "verdict": "approved",
            "summary": "Corrected extraction result.",
            "checksRun": ["npm run test:sandcastle"],
            "skippedChecks": [],
            "blockers": [],
            "prdNotes": [],
            "artifactPolicy": "Satisfied: no generated artifacts committed.",
            "remoteBranchReady": true,
            "issueComment": "Approved after extraction retry."
          }</review_result>`,
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  assert.equal(result.status, "approved");
  assert.equal(extractionPromptArgs.length, 2);
  assert.match(
    JSON.stringify(extractionPromptArgs[1]),
    /validation failed.*issueComment is required/,
  );
});

test("review extraction fails closed with failure artifacts after three invalid attempts", async () => {
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-artifacts-"));
  let extractorAttempts = 0;

  const result = await runRealMode({
    githubToken: "gh-test-token",
    artifactRoot,
    planIssues: async () => [
      {
        number: 7,
        title: "Fail closed extraction",
        branch: "sandcastle/issue-7",
      },
    ],
    listIssues: () => [
      {
        number: 7,
        title: "Fail closed extraction",
        body: "Fail closed after invalid extractor output.",
        labels: [{ name: "ready-for-agent" }],
        comments: [],
      },
    ],
    createIssueSandbox: async () => ({
      run: async (runOptions) => {
        if (runOptions.name === "implementer") {
          return {
            iterations: [],
            stdout: "Implemented extraction.",
            commits: [{ sha: "abc1234", message: "Implement extraction" }],
          };
        }

        if (runOptions.name === "reviewer") {
          return {
            iterations: [],
            stdout: "Reviewer approved but extractor is malformed.",
            commits: [],
          };
        }

        extractorAttempts += 1;
        return {
          iterations: [],
          stdout: "No structured result.",
          commits: [],
        };
      },
      close: async () => ({}),
    }),
  });

  assert.equal(result.status, "extraction-failed");
  assert.equal(extractorAttempts, 3);

  const issueArtifactDir = join(artifactRoot, "issue-7");
  assert.match(
    readFileSync(join(issueArtifactDir, "verdict.txt"), "utf8"),
    /extraction-failed/,
  );
  assert.match(
    readFileSync(join(issueArtifactDir, "summary.md"), "utf8"),
    /Review extraction failed after three attempts/,
  );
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
  assert.equal(args.BRANCH, "sandcastle/issue-7");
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
  assert.equal(args.BRANCH, "sandcastle/issue-7");
  assert.match(args.IMPLEMENTER_COMMITS, /abc1234 Wire selection/);
  assert.match(args.DIFF_CONTEXT, /branch diff/);
});

test("approved review results are parsed and validated from extractor stdout", () => {
  const result = parseReviewResult(`
    Extractor notes before the result.
    <review_result>{
      "verdict": "approved",
      "summary": "Implementation satisfies the selected issue.",
      "checksRun": ["npm run test:sandcastle"],
      "skippedChecks": [],
      "blockers": [],
      "prdNotes": ["No PRD drift found."],
      "artifactPolicy": "Satisfied: source-like changes only.",
      "remoteBranchReady": true,
      "issueComment": "Approved. Branch is ready for runner finalization."
    }</review_result>
  `);

  assert.equal(result.verdict, "approved");
  assert.deepEqual(validateReviewResult(result), []);
});

test("review result validation reports missing required schema fields", () => {
  const errors = validateReviewResult({
    verdict: "approved",
    summary: "",
  } as never);

  assert.match(errors.join("\n"), /checksRun must be an array/);
  assert.match(errors.join("\n"), /artifactPolicy must be a string/);
});

test("extraction prompt is read-only and requires one structured result block", () => {
  const prompt = readFileSync(".sandcastle/extract-review-prompt.md", "utf8");

  for (const expected of [
    "{{ISSUE_NUMBER}}",
    "{{ISSUE_TITLE}}",
    "{{ISSUE_BODY}}",
    "{{ISSUE_COMMENTS}}",
    "{{ISSUE_BRANCH}}",
    "{{LINKED_CONTEXT}}",
    "{{IMPLEMENTER_COMMITS}}",
    "{{REVIEWER_COMMITS}}",
    "{{DIFF_SUMMARY}}",
    "{{REVIEWER_STDOUT}}",
    "{{LOG_PATHS}}",
    "{{RETRY_FEEDBACK}}",
    "Do not edit files.",
    "Do not run commands.",
    "Do not push branches.",
    "Do not post GitHub comments.",
    "Do not close GitHub issues.",
    "Do not merge.",
    "Do not create pull requests.",
    "Do not edit labels.",
    "exactly one `<review_result>{...}</review_result>` block",
    "\"verdict\"",
    "\"summary\"",
    "\"checksRun\"",
    "\"skippedChecks\"",
    "\"blockers\"",
    "\"prdNotes\"",
    "\"artifactPolicy\"",
    "\"remoteBranchReady\"",
    "\"issueComment\"",
  ]) {
    assert.match(prompt, new RegExp(expected.replaceAll("/", "\\/")));
  }
});

test("review prompt binds scope, repair authority, verification, and artifact policy", () => {
  const prompt = readFileSync(".sandcastle/review-prompt.md", "utf8");

  for (const expected of [
    "{{ISSUE_NUMBER}}",
    "{{ISSUE_TITLE}}",
    "{{ISSUE_BODY}}",
    "{{ISSUE_COMMENTS}}",
    "{{ISSUE_BRANCH}}",
    "{{BRANCH}}",
    "{{SOURCE_BRANCH}}",
    "{{TARGET_BRANCH}}",
    "{{LINKED_CONTEXT}}",
    "{{IMPLEMENTER_COMMITS}}",
    "{{DIFF_CONTEXT}}",
    "Review issue #{{ISSUE_NUMBER}}",
    "Actively improve the branch",
    "Read `CONTEXT.md`, relevant ADRs, and `.sandcastle/CODING_STANDARDS.md`.",
    "Stress-test edge cases and add tests where useful.",
    "If you make changes, commit them as a single conventional commit.",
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
    "{{BRANCH}}",
    "{{SOURCE_BRANCH}}",
    "{{TARGET_BRANCH}}",
    "{{LINKED_CONTEXT}}",
    "Implement issue #{{ISSUE_NUMBER}}",
    "You are working on `{{SOURCE_BRANCH}}`, already created from `{{TARGET_BRANCH}}`.",
    "Read the project's domain and architecture docs before changing code",
    "`CONTEXT.md`",
    "`docs/adr/` if relevant",
    "`.sandcastle/CODING_STANDARDS.md`",
    "Use red-green-refactor where applicable",
    "Run `npm run typecheck` before committing.",
    "Run focused tests where relevant.",
    "with conventional commit messages",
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
  assert.match(dockerfile, /python3-dev/);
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

test("fixture-backed validation demonstrates real-mode orchestration without live GitHub mutation", async () => {
  const artifactRoot = mkdtempSync(join(tmpdir(), "sandcastle-validation-"));
  const result = await runFixtureBackedValidation({ artifactRoot });

  assert.equal(result.noSuitableIssue.status, "no-suitable-issue");
  assert.equal(result.approvedIssue.status, "approved");
  assert.deepEqual(result.sandboxBranches, ["sandcastle/issue-7"]);
  assert.deepEqual(result.phaseNames, ["implementer", "reviewer", "extractor"]);
  assert.deepEqual(result.commands, [
    ["git", "push", "origin", "sandcastle/issue-7"],
    [
      "gh",
      "issue",
      "comment",
      "7",
      "--body-file",
      join(artifactRoot, "issue-7", "summary.md"),
    ],
    ["gh", "issue", "close", "7", "--reason", "completed"],
  ]);
  assert.equal(existsSync(join(artifactRoot, "issue-7", "review_result.json")), true);
  assert.equal(readFileSync(join(artifactRoot, "issue-7", "verdict.txt"), "utf8"), "approved\n");
});
