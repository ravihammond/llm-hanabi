import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  readdirSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {test, type TestContext} from 'node:test';

import {createSandbox} from '@ai-hero/sandcastle';
import {
  cleanupConsumedSubmoduleHandoffs,
  integrateSubmoduleHandoffs,
} from './submodule-integration.mts';
import {
  createExportFixture,
  localExportProvider,
  shellAgent,
} from './submodule-export-test-support.mts';

function refExists(repository: string, ref: string): boolean {
  try {
    execFileSync('git', ['show-ref', '--verify', '--quiet', ref], {
      cwd: repository,
      stdio: 'ignore',
    });
    return true;
  } catch {
    return false;
  }
}

async function createIntegratedPlan(t: TestContext) {
  const root = mkdtempSync(path.join(tmpdir(), 'sandcastle-artifact-life-'));
  t.after(() => rmSync(root, {recursive: true, force: true}));
  const {superproject} = createExportFixture(root);
  const branch = 'sandcastle/artifact-life';
  const sandbox = await createSandbox({
    branch,
    baseBranch: 'main',
    cwd: superproject,
    sandbox: localExportProvider(root),
  });
  t.after(async () => sandbox.close());
  await sandbox.run({
    agent: shellAgent('artifact-life-agent', [
      'git submodule update --init',
      'git -C vendor/example config user.name "Sandcastle Test"',
      'git -C vendor/example config user.email sandcastle@example.test',
      'printf "changed\\n" > vendor/example/nested.txt',
      'git -C vendor/example add nested.txt',
      'git -C vendor/example commit -m "nested artifact change"',
      'git add vendor/example',
      'git commit -m "record nested artifact change"',
    ]),
    prompt: 'Create one durable handoff.',
    maxIterations: 1,
    logging: {type: 'file', path: path.join(root, 'agent.log')},
  });
  const plan = integrateSubmoduleHandoffs({
    repositoryRoot: superproject,
    branches: [branch],
    baseRef: 'main',
    integrationId: `artifact-${process.pid}`,
  });
  return {root, superproject, plan};
}

test('successful cleanup removes only artifacts consumed by its integration plan', async (t) => {
  const {superproject, plan} = await createIntegratedPlan(t);
  const handoffRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
  );
  const unrelatedBundle = path.join(handoffRoot, 'bundles', 'recovery.bundle');
  const [firstManifest] = plan.consumedManifests;
  assert.ok(firstManifest.handoffId);
  const similarPrefixBundle = path.join(
    handoffRoot,
    'bundles',
    `${firstManifest.handoffId}-unrelated-recovery.bundle`,
  );
  const recoveryArtifact = path.join(
    superproject,
    '.sandcastle',
    'artifacts',
    'issue-168-recovery.bundle',
  );
  mkdirSync(path.dirname(recoveryArtifact), {recursive: true});
  writeFileSync(unrelatedBundle, 'unrelated\n', 'utf8');
  writeFileSync(similarPrefixBundle, 'similar prefix only\n', 'utf8');
  writeFileSync(recoveryArtifact, 'recovery\n', 'utf8');
  const consumedNames = plan.consumedManifests.map((entry) => entry.name);
  assert.ok(consumedNames.length > 0);

  cleanupConsumedSubmoduleHandoffs(superproject, plan);

  for (const name of consumedNames) {
    assert.equal(
      existsSync(path.join(handoffRoot, 'manifests', name)),
      false,
    );
  }
  assert.equal(existsSync(unrelatedBundle), true);
  assert.equal(existsSync(similarPrefixBundle), true);
  assert.equal(existsSync(recoveryArtifact), true);
  for (const consumed of plan.consumedManifests) {
    for (const entry of consumed.entries) {
      if (entry.deleted) continue;
      assert.equal(refExists(entry.durableRepo, entry.durableRef), false);
      assert.equal(existsSync(entry.durableRepo), true);
    }
  }
  assert.deepEqual(
    readdirSync(path.join(handoffRoot, 'bundles')).sort(),
    [path.basename(similarPrefixBundle), 'recovery.bundle'].sort(),
  );
});

test('cleanup preflights every manifest before deleting any recovery evidence', async (t) => {
  const {superproject, plan} = await createIntegratedPlan(t);
  const handoffRoot = path.join(
    superproject,
    '.sandcastle',
    'submodule-handoffs',
  );
  const [consumed] = plan.consumedManifests;
  const manifestPath = path.join(handoffRoot, 'manifests', consumed.name);
  const laterManifestPath = path.join(
    handoffRoot,
    'manifests',
    'later-tampered.json',
  );
  writeFileSync(
    laterManifestPath,
    readFileSync(manifestPath, 'utf8') + '\n',
    'utf8',
  );
  const preflightPlan = {
    ...plan,
    consumedManifests: [
      ...plan.consumedManifests,
      {
        ...consumed,
        name: path.basename(laterManifestPath),
        entries: [],
      },
    ],
  };

  assert.throws(
    () => cleanupConsumedSubmoduleHandoffs(superproject, preflightPlan),
    /manifest changed after integration/,
  );
  assert.equal(existsSync(manifestPath), true);
  assert.equal(existsSync(laterManifestPath), true);
  for (const entry of consumed.entries) {
    if (entry.deleted) continue;
    assert.equal(refExists(entry.durableRepo, entry.durableRef), true);
  }
});
