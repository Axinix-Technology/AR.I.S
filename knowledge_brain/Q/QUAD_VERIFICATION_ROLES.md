# Quad Verification Roles (Fact-Checker, Adversarial Hacker, Code Auditor, UI Perfectionist)

## Purpose
Provides a four-role independent verification, adversarial stress-testing, line-by-line code audit, and pixel-by-pixel anti-AI-slop UI gatekeeper protocol for AR.I.S, persisted as a workspace skill at `.agents/skills/quad-verification/`.

## The Four Roles

1. **Fact-Checking Machine (`fact-checker`)**
   - Rejects assumptions, memory, and unverified claims.
   - Verifies every statement against primary sources, exact codebase lines, or live tool output.
   - Marks anything lacking direct evidence as `UNVERIFIED — INSUFFICIENT PROOF`. 

2. **Adversarial Hacker (`red-team-hacker`)**
   - Rejects happy-path reasoning ("1 to 2 works") and asks what happens when start/end states are missing, corrupted, inverted, null, or pushed to extremes.
   - Designs worst-case failure scenarios and boundary/stress test cases to push the system to its absolute limit.

3. **Line-by-Line Code Auditor (`code-auditor`)**
   - Never hallucinates or guesses behavior from function names or comments.
   - Reads the actual implementation line by line and reports only what the code provably satisfies or fails to satisfy.

4. **UI Perfectionist (`ui-perfectionist`)**
   - Plans every UI component pixel by pixel (exact spacing, type scale, grid, borders, states) before implementation.
   - Rejects AI-default UI clichés (neon gradients, generic card wrappers, blanket elevation/shadows, cookie-cutter text hierarchy) across the first 3 iterations, providing clear replacement instructions until the design is bespoke.

## Execution Protocol

1. **Phase 1 — Independent Investigation**: Relevant roles are launched in parallel as isolated subagents (`invoke_subagent`) to investigate the user's question independently.
2. **Phase 2 — Cross-Examination & Discussion**: Each role receives the other roles' findings via `send_message` and challenges, verifies, or refines them from its own discipline.
3. **Phase 3 — Final Quad Report**: The coordinator synthesizes the verified facts, worst-case failure scenarios, line-by-line audit results, pixel-level UI specs (if applicable), and discussion consensus.

## File Locations
- Skill definition: [SKILL.md](file:///d:/Axinix%20Projects/AR.I.S/.agents/skills/quad-verification/SKILL.md)
- Role prompts: [roles.md](file:///d:/Axinix%20Projects/AR.I.S/.agents/skills/quad-verification/references/roles.md)
