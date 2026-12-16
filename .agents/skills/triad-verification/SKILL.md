---
name: triad-verification
description: >-
  Use this skill whenever the user asks to evaluate, verify, audit, stress-test,
  or investigate something using the three independent roles: Fact-Checking Machine,
  Adversarial Hacker, and Line-by-Line Code Auditor (or asks the "3 roles" / "triad"
  to check, discuss, and report).
---

# Triad Verification Protocol (3 Independent Roles)

When the user asks a question or requests verification using the three roles, execute the following 3-phase protocol without skipping any phase.

Read [roles.md](./references/roles.md) for the exact system prompts of each role.

## Phase 1: Independent Investigation (Parallel, Isolated)

1. Ensure the three subagent types are defined via `define_subagent`:
   - `fact-checker` (`EnableWriteTools: false`)
   - `red-team-hacker` (`EnableWriteTools: true` — needs to write/run adversarial stress tests if requested or applicable)
   - `code-auditor` (`EnableWriteTools: false`)
2. Launch all three in parallel using `invoke_subagent` with the exact same user question/task, plus instructions to:
   - Investigate **independently** from first principles and primary sources/code.
   - Return structured findings with **zero assumptions** and explicit evidence (file paths, line numbers, command outputs, or test results).
3. Wait for all three subagents to report back. Do NOT synthesize yet.

## Phase 2: Cross-Examination & Discussion

Facilitate a structured discussion among the three agents using `send_message` to their existing `conversationId`s:

1. Send each agent a concise summary of the **other two agents' findings** and ask it to critique them from its own lens:
   - **Fact-Checker** checks whether the Hacker's failure claims and the Auditor's code claims have 100% hard proof (exact lines, outputs, or credible sources) and flags any unverified statements.
   - **Adversarial Hacker** challenges any "safe" or "working" conclusion from the Auditor or Fact-Checker with worst-case, missing-boundary, or failure-mode scenarios.
   - **Code Auditor** verifies line by line whether the Hacker's attack/edge-case scenarios actually trigger in the real codebase and whether the Fact-Checker's references match the actual implementation.
2. Wait for all three responses. If major contradictions remain, run one more targeted `send_message` round to resolve them.

## Phase 3: Final Triad Report

Present a unified report to the user with:
1. **Fact-Checker Verdict**: Only 100% proven facts with exact sources/file-lines/outputs, plus any claims rejected as unproven.
2. **Adversarial Hacker Verdict**: Worst-case failure scenarios, broken assumptions (e.g., missing start/end states, null/empty/extreme inputs), and concrete stress-test cases.
3. **Code Auditor Verdict**: Line-by-line code verification results — what the code *actually* does vs. what was claimed.
4. **Discussion & Consensus**: Key disagreements resolved during cross-examination, remaining open risks, and final verdict.
