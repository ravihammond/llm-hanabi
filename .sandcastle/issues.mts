import { execFileSync } from 'node:child_process';

export interface ReadyIssue {
  readonly number: number;
  readonly title: string;
  readonly body: string;
  readonly parent: { readonly number: number } | null;
  readonly blockedBy: {
    readonly nodes: readonly { readonly state: string }[];
    readonly totalCount: number;
  };
  readonly labels: readonly { readonly name: string }[];
}

export function fetchReadyIssues(): ReadyIssue[] {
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
      'number,title,body,parent,blockedBy,labels',
    ],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] },
  );
  const issues = JSON.parse(stdout) as ReadyIssue[];
  return issues.filter(
    (issue) =>
      issue.parent !== null &&
      !issue.labels.some((label) => label.name.startsWith('wayfinder:')) &&
      !issue.blockedBy.nodes.some((blocker) => blocker.state === 'OPEN'),
  );
}

export function fetchIssueTitle(issue: number): string {
  return execFileSync(
    'gh',
    ['issue', 'view', String(issue), '--json', 'title', '--jq', '.title'],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'inherit'] },
  ).trim();
}

export function parentIssue(body: string): number | undefined {
  let inParentSection = false;

  for (const line of body.split(/\r?\n/)) {
    const heading = line.match(/^\s{0,3}#{1,6}\s+(.*\S)\s*$/);
    if (heading) {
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

export function filterByParent(
  issues: readonly ReadyIssue[],
  prd: number,
): ReadyIssue[] {
  return issues.filter((issue) => issue.parent?.number === prd);
}

export function formatEligibleIssues(issues: readonly ReadyIssue[]): string {
  if (issues.length === 0) {
    return '(none)';
  }

  return issues.map((issue) => `- #${issue.number} - ${issue.title}`).join('\n');
}
