---
name: quad-verification
description: >-
  Use this skill whenever the user asks to evaluate, verify, audit, stress-test,
  design UI, or investigate something using the four specialized roles:
  Fact-Checking Machine, Adversarial Hacker, Line-by-Line Code Auditor, and
  UI Perfectionist (or asks the "roles" / "3 roles" / "4 roles" / "quad" to
  check, discuss, and report).
---

# Quad Verification Protocol (4 Specialized Roles)

When the user asks a question, requests verification, or plans a UI using the roles, execute the following 3-phase protocol without skipping any phase.

Read [roles.md](./references/roles.md) for the exact system prompts of each role.

## Phase 1: Independent Investigation (Parallel, Isolated)

1. Ensure the specialized subagent types are defined via `define_subagent`:
   - `fact-checker` (`EnableWriteTools: false`)
   - `red-team-hacker` (`EnableWriteTools: true` — needs to write/run adversarial stress tests if requested or applicable)
   - `code-auditor` (`EnableWriteTools: false`)
   - `ui-perfectionist` (`EnableWriteTools: false` — invoke whenever the task involves UI planning, layout, styling, or frontend components; enforces pixel-by-pixel specs and rejects AI-default UI clichés across 3 critique iterations before approval)
2. Launch the relevant roles in parallel using `invoke_subagent` with the exact same user question/task, plus instructions to:
   - Investigate **independently** from first principles and primary sources/code.
   - Return structured findings with **zero assumptions** and explicit evidence (file paths, line numbers, command outputs, test results, or pixel specs).
3. Wait for all invoked subagents to report back. Do NOT synthesize yet.

## Phase 2: Cross-Examination & Discussion

Facilitate a structured discussion among the active agents using `send_message` to their existing `conversationId`s:

1. Send each agent a concise summary of the **other agents' findings** and ask it to critique them from its own lens:
   - **Fact-Checker** checks whether claims have 100% hard proof (exact lines, outputs, or credible sources) and flags any unverified statements.
   - **Adversarial Hacker** challenges any "safe" or "working" conclusion with worst-case, missing-boundary, or failure-mode scenarios.
   - **Code Auditor** verifies line by line whether worst-case scenarios actually trigger in the real codebase and whether references match the actual implementation.
   - **UI Perfectionist** (on UI tasks) rejects the first 3 generic/AI-cliché UI choices (neon gradients, default cards, blanket elevation, cliché text hierarchy) and provides pixel-by-pixel replacement instructions.
2. Wait for all responses. If major contradictions remain, run one more targeted `send_message` round to resolve them.

## Phase 3: Final Quad Report

Present a unified report to the user with:
1. **Fact-Checker Verdict**: Only 100% proven facts with exact sources/file-lines/outputs, plus any claims rejected as unproven.
2. **Adversarial Hacker Verdict**: Worst-case failure scenarios, broken assumptions, and concrete stress-test cases.
3. **Code Auditor Verdict**: Line-by-line code verification results — what the code *actually* does vs. what was claimed.
4. **UI Perfectionist Verdict** *(when UI is involved)*: Pixel-by-pixel layout/type/spacing specification after passing the 3-rejection anti-AI-slop gate.
5. **Discussion & Consensus**: Key disagreements resolved during cross-examination, remaining open risks, and final verdict.
