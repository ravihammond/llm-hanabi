import { execFileSync } from 'node:child_process';

const PROJECT_NAME = 'sandcastle-llm-hanabi-dindtest';
const SERVICE_NAME = 'agent';

execFileSync(
  'docker',
  [
    'compose',
    '-f',
    '.sandcastle/compose.yaml',
    '--project-directory',
    '.sandcastle',
    '-p',
    PROJECT_NAME,
    'down',
    '--remove-orphans',
  ],
  { stdio: 'inherit' },
);

execFileSync(
  'docker',
  [
    'compose',
    '-f',
    '.sandcastle/compose.yaml',
    '--project-directory',
    '.sandcastle',
    '-p',
    PROJECT_NAME,
    'rm',
    '--stop',
    '-f',
    SERVICE_NAME,
  ],
  { stdio: 'inherit' },
);
