# Contributing conventions for xrag

We borrow GitHub workflow conventions from
[`openclaw/openclaw`](https://github.com/openclaw/openclaw) — a high-volume,
community-driven repo with battle-tested practices for AI-assisted PRs.
This doc summarizes openclaw's conventions and maps each one to **what
xrag actually adopts** vs **what we skip** (since xrag is a small library
with a single primary maintainer; not every openclaw rule scales down).

Source pages on openclaw — go check them when this drifts:

- [`CONTRIBUTING.md`](https://github.com/openclaw/openclaw/blob/main/CONTRIBUTING.md)
- [`.github/pull_request_template.md`](https://github.com/openclaw/openclaw/blob/main/.github/pull_request_template.md)
- [`.github/ISSUE_TEMPLATE/`](https://github.com/openclaw/openclaw/tree/main/.github/ISSUE_TEMPLATE)

## 1. Commit messages — Conventional Commits

**openclaw rule.** Every commit on `main` follows
[Conventional Commits](https://www.conventionalcommits.org/): `<type>(<scope>): <subject>`.
Recent main shows: `fix(security): align QQBot log sanitizer with CodeQL`,
`feat(channel) update yuanbao plugin github location (#74253)`,
`chore(ci): cover bundled channels in CodeQL PR guard`,
`docs(changelog): note secret comparison CodeQL remediation`. Subject is
imperative, lowercase first letter, no trailing period. American
English in code, comments, docs, and UI strings.

**xrag adoption: full.** Already documented in `CLAUDE.md` ("Conventional
Commits: `feat(parser):`, `fix(config):`, ..."). Use the same scope
vocabulary that maps to subdirs (`parser`, `chunker`, `config`,
`cli`, `client`, `library`, `tasks`, `claude`, `ci`).

## 2. Merge strategy — squash-merge

**openclaw rule.** Squash-merge is the default. Verified empirically:
PR #74942 had 3 commits in the PR branch but landed as a single commit
on `main` (`53dff569 fix: bounded directory scan actionable regression
(#74942)`). Every recent commit on `main` has exactly one parent — no
merge commits. The `(#NNN)` suffix on the squashed commit title is
GitHub's automatic insertion from a squash-merge.

**xrag adoption: full.** Use **Squash and merge** for every PR. Reasons:

- One PR ↔ one commit on `main` makes `git log` and `git bisect` trivial.
- The PR description is preserved as the squash commit body, so the
  full investigation lives at the merge commit.
- Branch-level commit hygiene during development (lots of "wip" /
  "fix lint" / "address review" commits) is fine because the squash
  collapses them.

**Branch deletion.** Delete the head branch on merge. openclaw does
this (head branches like `clawsweeper/clawsweeper-commit-...` are
short-lived and disappear).

## 3. PR template — structured but not bureaucratic

**openclaw rule.** Their template is heavy:

- Summary as four bullets (Problem / Why it matters / What changed /
  What did **not** change — explicit scope boundary).
- Change-Type and Scope checkbox grids.
- Linked Issue (`Closes #`) and bug/regression flag.
- Root Cause section for bug fixes.
- Regression Test Plan with explicit "smallest reliable guardrail" prompt.
- Environment / Steps / Expected / Actual blocks.
- Evidence (failing-test-then-passing / trace / screenshot / perf).
- **Human Verification** section: what the author personally verified
  beyond CI, edge cases checked, and explicitly what they did *not*
  verify.
- Review Conversations checkbox: bot review conversations are
  author-owned (resolve them yourself; don't leave for maintainers).
- Compatibility / Migration block: backward-compat? config/env changes?
  exact upgrade steps.
- Risks and Mitigations.

**xrag adoption: selective.** A small library doesn't need the
full template, but four sections are non-negotiable:

- **Summary** — the four-bullet shape (Problem / Why / What changed /
  What did NOT change). This is the most useful single thing in the
  openclaw template; the explicit scope boundary catches drift.
- **Test plan** — checklist of what was verified locally beyond CI.
- **Linked Issue** — `Closes #N` for bug fixes; `Refs <plan-id>` for
  cleanup-task work. For multi-issue PRs (parent/child decomposition,
  see CLAUDE.md), see §3.1 below — the form matters.
- **Risks / migration notes** — only when applicable. Skip when there
  are none rather than writing "None" everywhere.

Skip for now: Change-Type / Scope checkboxes (overkill at our size),
the full Environment matrix (no multi-platform install), explicit
Root Cause section (small bugs don't always have a postmortem-grade
analysis worth writing).

### 3.1 Close-keyword form (multi-issue PRs)

GitHub auto-closes referenced issues on merge **only** when the
keyword (`Closes` / `Fixes` / `Resolves`) appears on the same content
line as each issue reference. Headings, bold/italic, code spans, and
keyword-once-then-comma-list forms are silently skipped by the parser.

**Use** (any of these — pick whichever reads best for the PR body):

```markdown
Closes #19. Closes #20. Closes #21. Closes #22. Closes #23.
```

```markdown
- Closes #19
- Closes #20
- Closes #21
```

```markdown
Closes #19, closes #20, closes #21, closes #22, closes #23.
```

**Don't use:**

```markdown
## Closes

#19, #20, #21, #22, #23
```

The heading is not a keyword. None of the issues will auto-close on
merge, and you'll be doing manual `gh issue close` cleanup after the
fact (see PR #26 — the empirical lesson behind this section).

Verify before merging by running `gh pr view <N> --json
closingIssuesReferences` — the array should contain every issue you
intended to close. If it's empty, the form is wrong; fix it in the PR
body before squash-merging.

**Why a sub-section, not a one-liner.** The parent/child decomposition
rule in CLAUDE.md *guarantees* xrag will keep producing PRs that close
5–7 issues at once. One bad form on any of those PRs means seven manual
closes after merge — exactly the half-finished state the
"one-PR-per-parent" rule is trying to prevent.

## 4. PR scope discipline

**openclaw rule.** "One thing per PR; do not mix unrelated concerns."
Refactor-only PRs rejected unless a maintainer explicitly asked.
Test-only or CI-only PRs to fix known main failures rejected. Hard
cap of **10 open PRs per author** (auto-closed via `r: too-many-prs`
label past that).

**xrag adoption: spirit, not letter.** No 10-PR cap (we'd never hit
it). One concern per PR; refactor-for-refactor's-sake PRs discouraged.

### Size budget (hard)

If any of these is exceeded, **stop and split** before opening the PR:

| Metric | Soft target | Hard ceiling |
|---|---|---|
| Commits | ≤ 5 | ≤ 10 |
| Files changed (excluding lockfiles, generated) | ≤ 10 | ≤ 25 |
| Net lines (additions + deletions) | ≤ 500 | ≤ 1500 |
| Distinct concerns (one per row in `docs/TODO.md` or one bug) | 1 | 1 |

A doc-only PR can blow the line ceiling — a 35-file mechanical sweep
in one commit is much easier to review than 35 files mixed with code.
But it should still be its own PR.

### Branch ↔ scope contract

The branch name **is** the scope. If the work pivots away from the
branch's intent, **stop**. Either close the branch and start a new
one, or rename the branch to match what the work actually became.
Don't let a branch named `fix/timeout-bug` accumulate four unrelated
P1 refactors.

### "While we're at it" is a smell

When a fresh task surfaces mid-PR — "let me also fix this stale doc
reference," "while I'm in here, I should rename X" — file it in
[`docs/TODO.md`](TODO.md) and **defer** to a follow-up PR. The
momentum is cheap; the review cost isn't.

### Retrospective: PR #3 (the document you're reading was born from this)

PR #3 (`optimize-retrieve-tokens`) ended up with 23 commits, 64 files
changed, +3.4k / −1.1k lines — 5–10× over the recommended ceiling.
It bundled:

- 6 P0 bug fixes across two subsystems (library + client SDK).
- 2 strategic refactors (LIB-04 RagStack, LIB-05 eval consolidation).
- A 35-file doc sweep (stale `src/` and `rag_query` references).
- Tracker creation **and** task closures within the same PR.
- A new contribution-conventions doc (this one) **and** CLAUDE.md
  workflow updates.
- An integration-test scaffold.

What should have happened: 5–6 separate PRs, each focused. The branch
name (`optimize-retrieve-tokens`) named a task that was deferred to
backlog by the end of hour 1; that should have been the first
"stop-and-restart" signal.

### Rules learned from PR #3 (actionable)

1. **Set the scope ceiling before creating the branch.** "This PR
   does X. Y and Z are deferred." If you can't write that sentence,
   you're not ready to start.
2. **Branch name = scope contract.** When work pivots, stop. New
   branch.
3. **Doc-only sweeps get their own PR.** Even if "small."
4. **Strategic refactors go in their own PR.** Don't bundle P0 bug
   fixes (urgent, tactical) with multi-day refactors (designed,
   reviewed-as-architecture).
5. **Tracker work is meta — keep it separate from feature work.**
   Filing or closing tasks lives in its own commit (or its own PR if
   substantial). Mixing means a "fix bug X" PR also touches the
   tracker, which obscures the actual fix in the diff.
6. **Mid-session check-in: every 3 commits, ask "ship this PR and
   start fresh?"** AI-assisted iteration is fast; that speed makes
   it easy to keep adding work past the natural break point.
7. **For AI-delegated subagent work: scope tightly.** "Implement
   SDK-05" beats "fix all SDK P0s" — the second one produces one
   uncomfortably large diff, the first produces one reviewable one.

## 5. AI-assisted PRs

**openclaw rule.** AI PRs are first-class but **must be marked**:

- Mark "AI-assisted" in title or description.
- Note testing degree (untested / lightly tested / fully tested).
- Include prompts or session logs if useful.
- Confirm the author understands what the code does.
- If the author has Codex access, run `codex review --base origin/main`
  before opening and address findings.
- Resolve bot review conversations the author addressed.

**xrag adoption: full, except Codex review.** Mark Claude-assisted PRs
in commit messages (`Co-Authored-By: Claude ...`) and in the PR body
when the work was substantially AI-driven. Note testing degree. xrag
doesn't have GitHub Codex review wired up; use `/ultrareview` or the
local `make lint && make unit-test` pre-flight as the equivalent.

## 6. Issue templates

**openclaw rule.** Three templates: `bug_report.yml`,
`feature_request.yml`, `config.yml`. Bug reports require reproduction
steps, demonstrated impact, and remediation advice — reports without
those are deprioritized. Security reports go to a separate
`security@` email or vulnerability page.

**xrag adoption: deferred.** Single-maintainer repo with no current
external bug-report flow. Add when someone outside the team files an
issue. The shape to copy when we do: **bug report = reproduction +
impact + suggested fix; feature request = problem before solution.**

## 7. Maintainer culture (informational, not adopted)

**openclaw rule.** Benevolent dictator + 22 named subsystem
maintainers. Maintainer applications by email with PR-history evidence.
Review-conversation discipline (author resolves bot conversations they
addressed). `CODEOWNERS`-protected paths for security review surfaces.

**xrag adoption: nothing right now.** Single primary maintainer
(`@henryle97`). Skip CODEOWNERS until there's a co-maintainer.

---

## Quick-reference: what to do for this PR (and future ones)

1. **Branch name**: scope-style (`fix/<area>`, `feat/<area>`,
   `chore/<area>`, `docs/<area>`).
2. **Commit messages**: Conventional Commits. American English.
3. **PR title**: same shape as commit message (Conventional Commits +
   short subject). Example: `fix(client): document BinaryIO ownership
   contract on ingest`.
4. **PR body**: Summary (4 bullets), Test plan, Linked Issue, Risks
   when applicable.
5. **Merge**: **Squash and merge** (openclaw default). Delete branch
   on merge.
6. **AI-assisted**: mark in PR body; note testing degree.
