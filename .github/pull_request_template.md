<!--
Thanks for opening a PR!

PR title MUST follow Conventional Commits:
  <type>(<scope>): <description>

Examples:
  feat(runners): record the answer latency in each result row
  fix(validate): reject a result file with no rows
  chore(results): add the LongMemEval-S run for <system> <version>

Commitlint CI will enforce the format. See BRANCHING.md and CLAUDE.md
for branch and commit conventions.
-->

## What

<!-- Short summary of the change. One or two sentences. User-facing language. -->

## Why

<!-- Motivation / problem being solved. Link GitHub issues only (Closes #NNN). -->

## How tested

- [ ] `make check` is green
- [ ] Manual verification (describe):

## Checklist

**Code changes (adapters, runners, tooling):**

- [ ] Tests added/updated
- [ ] Docs updated (README / docs / docstrings) if user-facing
- [ ] `## [Unreleased]` in `CHANGELOG.md` updated if the change is user-visible
- [ ] An adapter touches only the memory layer: not the reader, prompt, judge or scorer, and it reads no answers or labels

**Result rows (`results/<kebab>` branch, `chore(results): ...`):**

- [ ] The row was produced by a runner, not written by hand
- [ ] `make validate` passes
- [ ] A reproduction artifact is provided and referenced by `reproduction_artifact_url` and `artifact_checksum`
- [ ] `provenance` is labelled honestly, with a `citation` when the row is not a maintainer run

**Discipline (CI will block if violated):**

- [ ] Commit messages follow Conventional Commits and use only public-facing terminology
- [ ] Branch name follows `<type>/<kebab-description>` (`BRANCHING.md`)
- [ ] PR title and body describe the change in public-domain terms

## AI-agent disclosure

<!-- If an AI agent (Claude, Copilot, Cursor, Aider, etc.) substantively authored this PR, disclose. -->

- [ ] AI-agent used: <none / Claude / Copilot / Cursor / other>
