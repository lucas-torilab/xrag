<!--
xrag PR template. See docs/contributing.md §3 for the conventions
this template encodes. Keep the four-bullet Summary shape; skip the
Risks section entirely when there are none rather than writing "None".
-->

## Summary

- **Problem.**
- **Why.**
- **What changed.**
- **What did NOT change.**

## Test plan

- [ ] `make lint`
- [ ] `make unit-test`
<!-- Add live-CLI / integration / manual checks here when applicable. -->

## Closes

<!--
ONE `Closes #N` per issue, each on its own content line.
GitHub's auto-close parser only fires on `Closes`/`Fixes`/`Resolves`
when the keyword is on the same content line as the reference — a
heading like `## Closes` followed by `#19, #20, #21` will silently
fail to close anything. See docs/contributing.md §3.1.

Single-issue example:
  Closes #42

Multi-issue (parent/child) example:
  Closes #19. Closes #20. Closes #21. Closes #22. Closes #23.

Verify before merging:
  gh pr view <N> --json closingIssuesReferences
-->

Closes #

## AI assistance

<!--
Note Claude/Codex involvement and testing degree:
  - untested / lightly tested / fully tested
Drop this section if the PR was hand-written and trivially verified.
-->
