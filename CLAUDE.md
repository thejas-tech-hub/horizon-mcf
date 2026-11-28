# CLAUDE.md — Rules for AI Coding Assistants

1. **Inspect before editing.** Read relevant files first; don't assume contents.
2. **Never fabricate.** No invented results, metrics, or "passing" tests. Report real command output only.
3. **Contracts are law.** Once `src/horizon_mcf/contracts.py` exists, follow it strictly. Don't change it without explicit approval from its owner (Thejas).
4. **Run `pytest` after every change** and report the actual outcome.
5. **Preserve the architecture.** Stage 1 (forecasting) → Stage 2 (MCF dispatch) → Stage 3 (PPO, gated stretch). Don't merge or reorder stages.
6. **Respect ownership** in `PROJECT_CONTEXT.md`; keep edits within your assigned module.
7. **Stay compatible** with Python 3.10–3.12 and the pinned `requirements.txt`.
8. Keep `PROJECT_CONTEXT.md` truthful; mark modules done only when code and tests exist.
