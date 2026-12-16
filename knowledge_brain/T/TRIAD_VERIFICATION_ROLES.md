# Triad Verification Roles (Fact-Checker, Adversarial Hacker, Code Auditor)

## Purpose
Provides a three-role independent verification, adversarial stress-testing, and line-by-line code audit protocol for AR.I.S, persisted as a workspace skill at `.agents/skills/triad-verification/`.

## The Three Roles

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

## Execution Protocol

1. **Phase 1 — Independent Investigation**: All three roles are launched in parallel as isolated subagents (`invoke_subagent`) to investigate the user's question independently.
2. **Phase 2 — Cross-Examination & Discussion**: Each role receives the other two roles' findings via `send_message` and challenges, verifies, or refines them from its own discipline.
3. **Phase 3 — Final Triad Report**: The coordinator synthesizes the verified facts, worst-case failure scenarios, line-by-line audit results, and discussion consensus.

## File Locations
- Skill definition: [SKILL.md](file:///d:/Axinix%20Projects/AR.I.S/.agents/skills/triad-verification/SKILL.md)
- Role prompts: [roles.md](file:///d:/Axinix%20Projects/AR.I.S/.agents/skills/triad-verification/references/roles.md)
