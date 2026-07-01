---
name: milestone-gate
description: Run the full verification gate for one RHP Document Intelligence milestone before committing — lint, type-check, tests, Definition-of-Done check, then the prescribed Conventional Commit + push, then confirm CI is green. Invoke at the end of every milestone and after each reflection-loop fix pass.
---

# Milestone Gate

Run this gate before declaring any milestone (or fix pass) done. Do not skip steps. Report
REAL output at each step — if anything is red, stop, fix, and re-run the gate from the top.

## 1. Static checks (from repo root)
```bash
ruff check .
black --check .
mypy backend
```
All must exit 0. If `black` reports formatting, run `black .` and re-run.

## 2. Tests
Run the milestone's exact prescribed commands from `Build_Plan_Detailed.md` (the `pytest -k …`
keywords, eval runner, or `npm test`), then the full suite:
```bash
pytest
```
For frontend milestones also: `npm test` and `npm run lint` in `frontend/`.
Live-API milestones (opt-in): note whether `RUN_LIVE=1 pytest -k …` was run or skipped, and why.

## 3. Definition of Done
Open the milestone in `Build_Plan_Detailed.md` and check EACH Definition-of-Done item against
reality — do not assume. Write out each item → met / not met. If any item is not met, the gate
fails; go fix it.

## 4. Architecture non-negotiables (quick re-check)
- HyDE default OFF (asserted in config)  · BM25 co-primary  · Parse QA + numeric-fidelity
  layers present  · provenance on every claim/tool result  · web facts a separate source class
  · abstention first-class  · swappable interfaces intact.

## 5. Commit & push
Only when steps 1–4 pass. Use the milestone's EXACT prescribed Conventional Commit message.
```bash
export PATH="$PATH:/c/Program Files/GitHub CLI"   # if gh is not on PATH
git add -A
git commit -m "<exact prescribed message>"
git push
```

## 6. Confirm CI green
Check the pushed commit's CI run before starting the next milestone:
```bash
gh run list --limit 1
gh run watch   # or gh run view <id>
```
If CI is red, fix it and repeat the gate. Do not start the next milestone on a red CI.

## Report back
A one-block summary: static ✅/❌, tests (counts), DoD (each item), non-negotiables ✅/❌,
commit hash, push done, CI status.
