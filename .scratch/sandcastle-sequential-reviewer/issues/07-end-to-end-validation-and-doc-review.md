Status: done
Type: AFK

# End-to-End Validation and Documentation Review

## Parent

`.scratch/sandcastle-sequential-reviewer/PRD.md`

## What to build

Validate the completed v1 Sandcastle sequential-reviewer setup as an end-to-end workflow and tighten any missing prompt, runner, or documentation details needed to make it safe to use.

This slice should prove the smoke path and the real-mode orchestration behavior without depending on long-running training, GPU access, W&B logging, generated artifacts, or manual issue/label mutation by agents. It should also review the changed files for consistency with the PRD and the unchanged coding standards file.

## Acceptance criteria

- [ ] `npm run sandcastle -- --smoke --stdout` validates the real Docker/Codex/GitHub auth plumbing without modifying repo files.
- [ ] `npm run sandcastle -- --smoke --iterations 2` proves smoke iteration behavior.
- [ ] The Docker image can be built with `npx sandcastle docker build-image --image-name sandcastle:llm-hanabi`.
- [ ] Real mode defaults to one issue and does not run if no suitable open `ready-for-agent` issue exists.
- [ ] A dry or fixture-backed validation path demonstrates deterministic issue selection, branch naming, stop behavior, extraction validation, artifact writing, and finalization decisions without touching unrelated GitHub PRDs.
- [ ] Prompt files consistently encode the decisions from the PRD: inline TDD, staged verification, PRD-as-context, artifact policy, no agent-owned issue mutations, and no expensive commands by default.
- [ ] The runner leaves `.sandcastle/CODING_STANDARDS.md` unchanged.
- [ ] Generated local artifacts stay ignored.
- [ ] The final implementation avoids porting Matt's full `agent-workflows` PR machinery.
- [ ] Any residual manual steps or known limitations are documented in the final handoff for the Sandcastle setup work.

## Blocked by

- `.scratch/sandcastle-sequential-reviewer/issues/06-runner-owned-finalization.md`

## Final handoff

- Added fixture-backed validation for the real-mode orchestration path without live GitHub issue mutation.
- Verified Docker image build, one-iteration smoke with stdout, two-iteration smoke, and focused Sandcastle tests.
- `.sandcastle/CODING_STANDARDS.md` remained unchanged.
- Generated Sandcastle logs and artifacts remain ignored by `.sandcastle/.gitignore`.
- Known v1 limitation: runner log paths in generated summaries are still reported as unavailable in this local slice.
