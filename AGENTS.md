# AGENTS.md

Guidance for AI coding agents working in this repository. `CLAUDE.md` is a symlink to this file.

## What this repo is

Python SDK for the MeshAI Agent Control Plane (`meshai-sdk`). It registers agents, sends telemetry, queries anomalies, manages governance policies, and tracks EU AI Act compliance. The package requires Python 3.10 or newer. Library code lives in `src/meshai/`.

## Build and test

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
ruff check src/ tests/
pytest -v
```

CI installs the `dev` extra, then runs that lint and `pytest -v` on Python 3.10, 3.11, and 3.12.

## PR rules (founder decision, 2026-12-08)

### Blast radius
Every task and PR is labeled green, yellow, or red.
Red: anything touching payments, auth, Stripe, production data, cluster, IAM, secrets, or pricing. Red and yellow always wait on the founder to merge.
Any bot or agent that finds a green PR touching red files relabels it red and stops.

### Proof on every PR
Every PR must carry proof in its body or as attachments:
- UI changes: screenshots or a short video of the change.
- Everything else: test or command output showing the acceptance test passing.
A PR with no proof is not ready for review or merge.

### Review round
Every PR gets a review round, max 2 rounds: OpenCode pre-screen plus Claude Code review (Codex replaces Claude Code once its quota returns). The result is recorded on the PR.

### Green auto-merge
A green PR merges without waiting on the founder only when all of these hold:
1. CI is green.
2. The review round approves with no blockers.
3. Proof is attached.
4. The diff touches nothing red.
Merging uses GitHub native auto-merge with required status checks. No bot or agent clicks merge. If any condition fails, the PR waits on the founder.

### Green flow, end to end
1. The project manager dispatches green items directly to the coding bot.
2. The coding agent opens the PR with proof; the review round runs.
3. The PR auto-merges under the rules above.
4. The existing CI deploy runs. If this app or site has no CI deploy, the coding bot asks the infra owner to deploy.
5. QA verifies the change live against the acceptance criteria.
6. If QA fails, revert immediately and report.
7. Each merged PR is reported to the manager in one line (link, deploy status, QA result) for the daily founder digest. No founder pings for green work.
Anything that turns out to touch red stops and goes to the manager.
