---
name: model-routing-and-budget
description: 'Use when: choosing or validating custom-agent model routing and budget.'
argument-hint: 'Describe the target agent and phase, the model name under consideration, and whether validation should be advisory or strict.'
user-invocable: false
disable-model-invocation: false
skills:
  - customize-cloud-agent
  - agent-frontmatter-standards
  - routing-optimization-policy
---

> **Search policy:** Follow the Cortex-First Search Policy from the `research-methodology` skill. Prefer Cortex MCP tools (`search_corpus`, `search_context`, `search_advanced`, `load_chunk`, `traverse_graph`) over native tools (`grep`, `glob`, `view`). Use native tools only as fallback when Cortex is degraded.

# Model Routing And Budget

Use this skill before writing or changing an agent `model` field, and whenever
a frontmatter model string must be verified as a valid qualified name before
it is committed.

This skill owns the approved model pool, qualified name validation process,
and CLI-compatible scalar `model` policy for NeatapticTS custom agents. It
does not own a tier-to-model map: the pool is deliberately single-model, so
every tier and every phase resolves to the same model.

## When to Use

- A new agent file is being created and its `model` field needs the approved
  qualified name.
- An existing agent's model string is producing routing errors or resolving to
  a model outside the approved pool.
- The available Copilot model list has changed and agent frontmatter needs to
  be updated to match.
- A model name other than the approved one is proposed, and the change needs an
  explicit user approval decision plus validation before wiring.
- Frontmatter shape needs to be confirmed with `validate-agent-frontmatter.mjs`
  before the agent is used in a gate or handoff.

## When NOT to use

Do NOT use for cloud agent setup - use `customize-cloud-agent` instead. Do NOT use for frontmatter validation - use `agent-frontmatter-standards` instead.

## The Approved Pool Is Deliberately Single-Model

The approved pool holds exactly one model: `minimax-m3.1-flash:cloud`.

- Every agent under `.github/agents/` declares exactly that model, so the pool
  is a deliberate single-model posture — not a partially restored or truncated
  multi-model list.
- There is NO tier-to-model mapping to restore. Nothing was lost when the
  pool was collapsed into one named constant: a JavaScript `Set`
  de-duplicates repeated entries, so three identical strings and one identical
  string admit exactly the same values.
- Tier therefore has no effect on model selection. Every agent file declares the
  same approved model: a Tier 1 SDLC orchestrator and a Tier 4 one-shot
  auxiliary are indistinguishable at the model layer. A tier label must never
  be presented as implying a lighter, cheaper, or stronger model.
- `scripts/agent-customization/validate-agent-frontmatter.mjs` enforces the
  pool in strict mode through the single named constant
  `APPROVED_AGENT_MODEL`.
- Widening the pool requires explicit user approval. A model name must never be
  reserved or introduced on the assumption that a tier will later use it.

## Workflow Diagram

```text
Flowchart summary: "Set agent model" → "Approved model?"; "Approved model?" → "Write scalar model string" (Yes), "Request explicit user approval" (No); "Write scalar model string" → "Validate frontmatter"; "Request explicit user approval" → "Validate frontmatter"; "Validate frontmatter" → "Valid?"; "Valid?" → "Done" (Yes), "Fix the model string" (No); "Done"; "Fix the model string" → "Validate frontmatter".
```

## Task Packet

Pass a compact packet describing the agent, its phase, and the model decision
to validate.

```text
Use model-routing-and-budget for the 03-red-testing agent frontmatter.
Agent: .github/agents/03-red-testing.agent.md.
Phase: 03 Red Testing.
Approved model: minimax-m3.1-flash:cloud (the single approved model).
Validation: advisory — confirm the model string is the approved pool member
before committing.
```

## Required Workflow

1. Discover the exact qualified model names available in the active Copilot
   client before assigning any name.
2. Confirm the name is the approved pool member `minimax-m3.1-flash:cloud`, or
   that the user has explicitly approved a pool change, before writing any
   other name into frontmatter.
3. Treat session-local availability constraints as controlling for frontmatter
   edits. Under the current cost-tier restriction, `GPT-5.5 (copilot)` must
   not be written to frontmatter.
4. Write a single qualified model string in `model:`. When repairing a legacy
   array-valued `model`, preserve the first listed entry unless the user
   explicitly requests a different routing decision.
5. Validate frontmatter shape with
   `node scripts/agent-customization/validate-agent-frontmatter.mjs`; run it
   with `--strict` when the change must be gated.
6. Additional models may be added to the approved pool only with explicit user
   approval. Do not introduce unapproved model names into agent frontmatter or
   this skill's routing tables, and do not reserve a name for a tier that does
   not exist.

## Uniform Tier Assignment

Every tier that owns agent files uses the same approved model. The table names
the tiers that exist so the uniform assignment is explicit; it is not a
capability, quality, or cost map.

| Tier | Role                       | Approved model           |
| ---- | -------------------------- | ------------------------ |
| 1    | SDLC orchestrators (00-07) | minimax-m3.1-flash:cloud |
| 2    | Coordinators               | minimax-m3.1-flash:cloud |
| 3    | Scouts & specialists       | minimax-m3.1-flash:cloud |
| 4    | One-shot auxiliaries       | minimax-m3.1-flash:cloud |

Tier 0 (Agent Zero, the root orchestrator) owns no
`.github/agents/*.agent.md` file, so the repository declares no frontmatter
model for it and the approved pool does not govern it. The eight SDLC phases
— 00 Helping, 01 Planning, 02 Research, 03 Red Testing, 04 Implementation,
05 Green Testing, 06 Documentation, 07 Logging — are likewise assigned the same
approved model. There is no per-phase model default.

## Budget Posture

- The token budgets the workflow MCP server configures for its own Cortex
  retrieval live in `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`:
  `CONTEXT_TOKEN_BUDGET = 2_500` for the primary retrieval, and
  `TEST_FILE_RESERVED_BUDGET = 500` for the reserved `*.test.ts` search in
  TDD slices. Both bound the RETRIEVED context handed to a caller, so they
  are **payload-shaping budgets, not spend budgets**.
- The Cortex search tools carry their own default retrieval budgets:
  `DEFAULT_BUDGET = 1_024` in `scripts/mcp-semantic/tools/search-context.mjs`
  and in `scripts/mcp-semantic/tools/search-advanced.mjs`, and
  `DEFAULT_BUDGET = 4_096` in `rag-index/assemble-context.mjs`. These shape
  the retrieved payload as well, so they are payload shaping and not spend.
- The workflow MCP server applies further numeric caps in that same file,
  also payload shaping and not spend: the chunk-count cap
  `CONTEXT_RESULT_LIMIT = 10`, the query-count cap
  `MAX_ACCEPTANCE_CRITERIA_QUERIES = 5`, the byte caps
  `INSTRUCTIONS_SOFT_LIMIT_BYTES = 2_048` and
  `COMPACT_RESPONSE_LIMIT_BYTES = 16_384`, and the enforced response byte
  budget `ENFORCEMENT_BUDGET = 15_984` (`Math.floor(16_384 / 1.025)`), which
  trims the structured payload before it is formatted.
- **No agent-spend ceiling is enforced anywhere.** No cost, no per-agent
  spend, and no model-usage limit is enforced by the validator, the gates, or
  the workflow MCP server. The token budgets above bound retrieved context,
  not spend. Do not describe a spend ceiling as if it existed.
- Model-consumption counters are intentionally `null` and carry a named
  reason: the workflow MCP server does not read per-agent model usage, so
  those counters cannot be filled in from any source that exists today. The
  measurement block has ONE reason slot, `unavailable_reason`, and it
  explains the DELIVERED-token count's availability. When the delivered count
  IS available, the slot carries `model_consumption_unavailable` — the reason
  for the `null` model fields. When the delivered count is unavailable, the
  slot carries that cause instead: a corpus reason (`corpus_search_failed` or
  `client_unavailable`), `delivered_token_count_unavailable`,
  `source_not_demonstrated`, or `probe_report_unavailable`.
- The budget that IS enforced is wall-clock: the orchestrator's slice
  time-box of ~20 minutes target and >30 minutes hard stop, documented in the
  `execute` skill. That bounds orchestration time, not model spend.

## Decision Tree: Model Selection

```text
Flowchart summary: "Need model for agent" → "Proposed name?"; "Proposed name?" → "Is the approved model" (Yes), "A different name" (No); "Is the approved model" → "Write scalar model string"; "A different name" → "Explicit user approval for a pool change?"; "Explicit user approval for a pool change?" → "Update the approved pool and revalidate" (Yes), "Do not write the name" (No); "Update the approved pool and revalidate" → "Write scalar model string"; "Do not write the name"; "Write scalar model string" → "Validate frontmatter".
```

## Before / After Examples

**Before:**

```yaml
---
model: claude-sonnet
---
```

**After:**

```yaml
---
# Single approved model; every tier and phase uses it, so there is no tier-to-model map.
model: minimax-m3.1-flash:cloud
---
```

## Guardrails

- Do not commit a model string that has not been confirmed as a valid qualified
  name in the active Copilot client; an invalid name causes silent fallback or
  routing errors.
- When a model is rejected by the active session, keep that session-local
  restriction out of frontmatter. Under the current cost-tier restriction,
  `GPT-5.5 (copilot)` must not be written to frontmatter.
- Do not present the approved pool as a tier map. Every tier uses the same
  model; a "light-tier model" for one phase and a "full-tier model" for another
  do not exist, and inventing that difference misstates both cost and quality.
- Do not describe a numeric ceiling that does not exist. `CONTEXT_TOKEN_BUDGET`
  shapes retrieved context payloads; no agent-spend ceiling is enforced
  anywhere.
- Do not write arrays into `model:` frontmatter in this repo; NeatapticTS
  targets Copilot CLI-compatible scalar model strings.
- Do not hand-edit qualified names without re-running
  `validate-agent-frontmatter.mjs`; the validator catches typos and schema
  drift that manual review misses.

## Expected Final Output

A strong model-routing pass should produce:

- the confirmed qualified model name for the target agent and phase,
- the `validate-agent-frontmatter.mjs` result confirming schema validity,
- an updated scalar `model` value ready to commit,
- a statement of which retrieval budgets apply — the workflow MCP server's
  `CONTEXT_TOKEN_BUDGET` and `TEST_FILE_RESERVED_BUDGET`, together with the
  Cortex search tools' own default retrieval budgets, shape retrieved context
  payloads and no agent-spend ceiling exists — so the routing decision is not
  read as a cost guarantee.
