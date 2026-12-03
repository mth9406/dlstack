### Opening a PR

Invoked at the end of a code playbook when the project uses PRs. Every commit and push waits for the owner's approval.

Work from a branch off trunk, and keep unrelated work out of it. Shape the history into small, landable commits. Before you ask to commit, reread the whole diff and cut slop yourself, then run **no-comments**. The pre-commit hook must pass. Never bypass it with `--no-verify`.

Title: `type(scope): subject`, naming a real symbol when one carries the change. Body: a one-minute briefing under 40 lines with these `##` headings in order, dropping empty ones: `## Why`, `## What changed`, `## Scope`, `## Tradeoffs` (only rejected alternatives a reviewer would otherwise ask about), `## Blast Radius`, `## Verification`. Verification names the run directories or commands behind every number. Put long logs and tables in a file or a PR comment and link them. Never paste a server address, a host name, or a credential.

Stack follow-ups by base branch. After the owner approves the push, open the PR ready for review, with `gh pr create` and no `--draft`.
