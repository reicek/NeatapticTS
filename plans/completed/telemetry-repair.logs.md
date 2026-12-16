# Telemetry repair — companion log

**Plan id:** `telemetry-repair` — **Tracker:** `plans/telemetry-repair.plans.md` — **research artifact:** `plans/telemetry-repair.research.md`

## Author provenance

The 2026-11-29 `01-planning` (Tier 1) AUTHOR pass wrote `plans/telemetry-repair.plans.md` and this companion log, tracker-only: no production byte, no test byte, no spec byte, no bundle byte, no generated-doc byte, no commit, no branch, no PR and no mutating git command was made. The four read-only Tier-3 scouts listed in the tracker (`telemetry-provenance-scout`, `slice-ledger-contract-mapper`, `db-config-scout`, `model-budget-scout`) produced the evidence in `plans/telemetry-repair.research.md`, and the merge was performed centrally by the orchestrator.

## Gate evidence

The author pass ran the ONE consolidated `slice-advancement` gate exactly once, against `--slice-id=TR-S1-red` with `--changed-files` naming that slice file set; the sub-gates were never run individually. The verdict below is the AUTHOR self-check and is NOT a green light, and the companion validator runs come from the same author pass.

### Author self-check — 2026-11-29, `01-planning` (Tier 1) AUTHOR instance

**THE TRANSCRIPT TABLE IS NOT REPEATED HERE.** The gate ran, its verdict is recorded below in one line per command, and every per-slice closure verdict is carried in structured form by the 30 `telemetry_ledger:` blocks and the 30 `slice_summary:` blocks of this log.

- `slice-advancement` (the ONE consolidated run, `--slice-id=TR-S1-red`; the sub-gates were never run individually) — **PASS**, `pass: true`, severity FULL, `gateCount: 7`, `failedGates: []`, `erroredGates: ["code-coverage"]`, `timedOutGates: []`, `timeoutOverheadMs: 60000`, owner orchestrator (Agent Zero). `gatesRun`: `plan-sync` PASS, `step-packet` PASS, `plan-slice-quality` PASS, `plan-command-lint` PASS (`fixHint: null`), `shared-validation` PASS (`fixHint: null`), `code-coverage` `pass: false` with `gate_error: true`, `specialist-review` PASS. `planCommandLintPlan` and `specialistReviewPlan` are `plans/telemetry-repair.plans.md`. The `--changed-files` set was the plan, this log, the research artifact, `plans/README.md`, `plans/Roadmap.md`, the racer plan and log, and `data/mcp-session-override.json`.
- `code-coverage.gate.mjs --json` (as a sub-gate) — **ERRORED**, a tool error that the gate contract treats as SKIPPED, not FAILED (`failedGates: []`, overall `pass: true`), so this plan was not blocked. Root cause, a PRE-EXISTING repo-wide tooling defect and NOT a property of this plan: `scripts/agent-customization/gates/slice-advancement.gate.mjs:318-320` hard-codes `--exemptions=coverage/coverage-exemptions.json` for every FULL run; that file is git-ignored (`.gitignore:114 coverage*/`), never tracked (`git ls-files coverage/` is empty) and absent on this host, so `code-coverage.gate.mjs:367-386 loadExemptions` falls through to `JSON.parse('coverage/coverage-exemptions.json')` and throws `SyntaxError: Unexpected token 'c', "coverage/c"... is not valid JSON` (`code-coverage.gate.mjs:385:15`, `main` `:549:7`, Node.js v26.5.0). It fires on every FULL-severity consolidated run in every plan and clone. Recorded, routed to `00-helping`, and deliberately NOT absorbed into R1–R5 so the plan stays inside the "small blocking" boundary.
- `validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` — **PASS**, `ok: true`, 0 errors, 0 warnings, plan status `WIP`.
- `validate-plan-sync.mjs --plan=plans/neatracing-voxel-racer.plans.md` — **PASS**, `ok: true`, plan status `PLANNED`.
- `validate-plan-sync.mjs --plan=plans/cortex-plan-first-retrieval.plans.md` — **PASS**, `ok: true`, plan status `WIP`.
- `npm run plans:stale-wip:gate` — **PASS**, `pass: true`, `stalePlans: []`, `plansChecked: 7`.
- `neataptic-validation-mcp:get_active_validation_allowlist` — **PASS**, plan `plans/telemetry-repair.plans.md`, active step 1 `[WIP]`, active slice `TR-S1-red`, `allowlistAuthority: active-step.validation`, `validationCommandsMatch: true`.
- `slice-ledger` gate — **NOT RUN (deliberately)**: with no closed slice of this plan in scope it MUST report the non-green `VACUOUS` verdict, and running it would produce a green-looking result that measures nothing — precisely the failure mode R3 exists to remove. This log now carries 30 closed slices and the gate is the live record; see the `## Compaction record`.

## Measured baseline at authoring time (2026-11-29)

| Surface                                                                                                     | Measured value                                                                                                                                                                                                                                                                                                                                                                       |
| ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `logs/telemetry/trace.jsonl`                                                                                | 9 records, every one carrying the identical `duration_ms: 250`, all with mtime `2026-11-27 19:38:43` — unit-test fixtures written into the real sink by `src/observability/telemetry/telemetry.exporter.test.ts:826-850`                                                                                                                                                             |
| `logs/telemetry/metric.jsonl`, `logs/telemetry/log.jsonl`                                                   | 9 records each, no measurement field at all                                                                                                                                                                                                                                                                                                                                          |
| `logs/slice-ledger/tool-executions.jsonl`                                                                   | 6 635 rows with `seq`, `slice_id`, `session_key`, `bucket`, `outcome` — no `duration_ms`, no token usage                                                                                                                                                                                                                                                                             |
| `logs/telemetry/settings.json`                                                                              | `schema_version: 1`, `enabled: true`, all three signals true, `exporter: { type: jsonl, path: "." }`; `ensure-local-telemetry.mjs --check --json` reports `state: OK`, `canonical: true`, tracked hook registration complete under `PostToolUse` and `PostToolUseFailure`                                                                                                            |
| `cortex-index` gate                                                                                         | CRASHES with native `libsql` stderr (`sync error: io: msg=metadata file exists`, Windows error 123) at `node_modules/libsql/index.js:89` and prints NO JSON, because the ambient `.env` values are inherited by the gate child                                                                                                                                                       |
| `cortex-index` gate, SAME COMMAND with `TURSO_DATABASE_URL` / `TURSO_SYNC_URL` / `TURSO_AUTH_TOKEN` CLEARED | **PASSES**: `"pass": true`, `index_fresh: true`, `index_documents: 1868`, `corpus_mcp_alive: true`, `workflow_mcp_alive: true`, all NINE families `fresh: true` with empty `stalePaths`. The A/B pair proves the crash is the inherited ambient environment, NOT a broken index.                                                                                                     |
| `cortex-first-search` gate                                                                                  | reports `index_documents: 1867`, `index_chunks: 23597`, `corpus_mcp_alive: false` — the liveness half is the env-shadowed smoke defect; `index_fresh: false` is genuine staleness of one plan path                                                                                                                                                                                   |
| `cortex` MCP server                                                                                         | HEALTHY: `total_documents: 1867`, `total_chunks: 23597`, `last_build_timestamp: 2026-11-29T02:06:24.506Z`                                                                                                                                                                                                                                                                            |
| in-process `searchContext` (the call `neataptic-workflow-mcp.mjs:1512` makes)                               | **THROWS** `SERVER_ERROR: Server returned HTTP status 404` with the ambient `TURSO_*` variables inherited — the placeholder primary reaches the driver. With those variables cleared: `OK token_count=2466 chunks_in_context=7`, `total_chunks_retrieved: 20`, `budget_consumed: 2466 / 2500`, `dense_state: "warm"`, `rerank_state: "warm"`. Same query, same filter, same options. |
| `neataptic-workflow-mcp:get_slice_context --slice-id=TR-S1-red` (live, this plan)                           | `context.chunks: []`, `context.token_count: 0`, `context.token_count_measured: false`, `usage.available: false`, `usage.context_tokens_delivered: null`, `usage.unavailable_reason: "delivered_token_count_unavailable"` — the reason-less catch at `neataptic-workflow-mcp.mjs:1513-1515` discarded the 404.                                                                        |
| direct `cortex search_context` with the IDENTICAL query and filter                                          | `token_count: 2466`, `chunks_in_context: 7`, `total_chunks_retrieved: 20`, `dense_state: "warm"`, `rerank_state: "warm"`, `budget_remaining: 34` — the corpus was healthy all along.                                                                                                                                                                                                 |
| prior telemetry closure (`P5-S27A-green`)                                                                   | `slice-ledger` gate reported `verdict: VACUOUS`, `checked: 0`, reason `no-done-slice-in-scope`, `llm_token_consumption` UNAVAILABLE, `session_to_slice_binding` UNAVAILABLE, and `get_slice_context` returned `usage.available: false` with `unavailable_reason: delivered_token_count_unavailable`                                                                                  |
| index freshness                                                                                             | `rag-index/data/freshness-manifest.json` reports family `plan` stale for `plans/neatracing-voxel-racer.plans.md`; the other eight families are fresh with empty `stalePaths`                                                                                                                                                                                                         |

## Slice ledger blocks

Closed slices of this plan append their `telemetry_ledger:` block to the END of this file - the sanctioned writer appends at EOF (`write-slice-ledger.mjs:891`), and the shipped `plans/completed/opentelemetry-slice-telemetry.logs.md` holds its canonical blocks the same way; that writer is the ONLY writer of the block and this file is never hand-authored into the block format. The FIRST closed slice (`TR-S1-db`) owns the first MEASURED block, and that block IS on disk - it was written by the retry recorded below, after the writer was repaired. Until a slice closes, this plan legitimately has NO block and the `slice-ledger` gate MUST report a NON-GREEN vacuous verdict for this plan rather than a green one.

### `TR-S1-db` - the ledger block was NOT written at the closure instant (the sanctioned writer refused, measured) - RESOLVED, see the retry below

- First attempt - `node scripts/telemetry/write-slice-ledger.mjs --plan plans/telemetry-repair.plans.md --slice TR-S1-db --status "[DONE]" --otel-state NO-DATA --validation <the three recorded commands>` -> **exit 1**, stderr `refusing to write the ledger into .../plans/telemetry-repair.logs.md: usage.token_usage: an unavailable usage counter carries no reason`. Nothing was written, and the transient dispatch record survives the refusal (the refusal precedes the delete), so the closure is retryable without a re-dispatch once the writer is repaired.
- Root cause, at the line level: the dispatch record `logs/slice-ledger/dispatch/telemetry-repair__TR-S1-db.json` carries `context_tokens_delivered: null` (the dispatcher could not measure the delivered context tokens - the same `delivered_token_count_unavailable` reason the MCP slice context reports) together with a valid `started_monotonic_ns` base, so `write-slice-ledger.mjs:781-798` takes the measured branch and sets `tokenReason = null`; `buildUsage` (`:631-645`) then emits `usage.token_usage` as unavailable without a reason; `validateUsageCounter` (`telemetry-contract.mjs:638-642`) requires a non-empty reason for an unavailable counter, so `validateLedgerBlock` fails and the writer refuses at `:846-852`.
- Not slice-specific: 7 of the 12 live dispatch records carry `context_tokens_delivered: null` and all 12 carry a valid monotonic base, so the measured branch - and therefore the refusal - is the normal path. Every Phase-1 closure of this plan is blocked by it until the writer carries a named reason token for a null delivered-token count. No test covers the combination (every dispatch record written by `write-slice-ledger.test.mjs` carries a number), so the writer's own suite stays green over the defect.
- Consequence: the `slice-ledger` gate reports `missing-ledger` for `TR-S1-db` - the one red gate of this closure, caused by the writer defect and by nothing in the slice. Routed to `00-helping` (the writer is in no slice's `files_to_change` in this plan) and captured as a learning event in `.github/ai-learning/learning-log.jsonl`. The six-field summary below is the slice's closure record: it carries the same numbers the writer would have emitted, with the unavailable token counter reported as NULL with its reason.
- Resolution (appended after the fact; the refusal record above is kept verbatim and was not rewritten): the defect was a one-line reason-propagation fault in `scripts/telemetry/write-slice-ledger.mjs` - the measured branch set `tokenReason = null` unconditionally, so the token counter, whose own `context_tokens_delivered` was `null`, was emitted as `available: false` with `unavailable_reason: null`, which `validateUsageCounter` rejects. The measured branch now derives the token reason from the token count's own availability (`typeof record.context_tokens_delivered === 'number' ? null : REASON_DELIVERED_TOKEN_COUNT_UNAVAILABLE`), so `measurement_state` stays `'MEASURED'`, `duration_ms` stays the real monotonic delta, and the unavailable token counter carries the repo's already-shipped reason token `delivered_token_count_unavailable` with `context_tokens_delivered: null` - never `0`. The reason token is the existing one (`REASON_COUNT_UNAVAILABLE` in `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:183`), not a newly invented one.
- Red first: a red case was added first (`scripts/telemetry/write-slice-ledger.test.mjs`, "writes a MEASURED ledger with an unavailable token counter when the dispatch record carries NO delivered tokens") - the baseline 42/42 green became 1 failed / 42 passed / 43 total against the pre-fix writer, and the fix turned it 43/43 green.
- The retry: `node scripts/telemetry/write-slice-ledger.mjs --plan plans/telemetry-repair.plans.md --slice TR-S1-db --status "[DONE]" --otel-state NO-DATA --validation <the three recorded commands>` -> **exit 0**, "the ledger for telemetry-repair/TR-S1-db is written into .../plans/telemetry-repair.logs.md (measurement_state: MEASURED, the transient dispatch record is removed)". The transient record `logs/slice-ledger/dispatch/telemetry-repair__TR-S1-db.json` was removed by the writer, and the residue pruner inspected the 11 sibling records and removed 0.
- The on-disk block: the `telemetry_ledger:` block for `TR-S1-db` is at the END of this file and carries `measurement_state: 'MEASURED'`, `duration_ms: 1289253`, `usage.token_usage.available: false` with `unavailable_reason: 'delivered_token_count_unavailable'` and `context_tokens_delivered: null`, and `usage.tool_executions.available: true` with a non-zero count. The `slice-ledger` gate now reports `pass: true`, `failures: []`, `checked: 1`, `verdict: VERIFIED` for `TR-S1-db` - the `missing-ledger` failure is cleared. The `duration_ms` of 1 289 253 is the real monotonic delta from the original dispatch base to the retry instant, so it is legitimately larger than the 426 784 ms that the six-field summary below measured at the earlier closure instant - both are real measurements at their own instants and neither is fabricated. No log was compacted and no broad suite was run.

## Rewrite provenance — 2026-11-29, 01-planning (Tier 1) AUTHOR instance (tracker-only)

The tracker was rewritten, not appended to: `plans/telemetry-repair.plans.md` went from 2 089 lines / 46 single-command slices to 348 lines / 12 slices (2 phases · 3 steps · 37 h; every slice ≤ 4 h and ≤ 3 files, every step ≤ 5 slices). Planner-only: no production byte, no test byte, no spec byte, no generated-doc byte, no commit, no branch, no PR and no mutating git command. The superseded draft is preserved outside the repository (`%TEMP%\telemetry-repair.plans.legacy.md`); it is not tracked, not archived and not digested.

Retired from the superseded draft: the fabricated SHA-256 digest column (the PC-15 digest was the digest of the empty string), the tracked-gzip archive, the transcribed "frozen inventory", the 19 single-command slices and the "reduce tracked growth" claim the plan cannot measure. Preserved: the confirmed R1–R5 defects with their measured evidence, the explicit VS Code / MCP / local-telemetry audit (findings A–E), the R6 NeatRacing compaction target (11 635 036 bytes / 46 488 lines, measured) and the R7 repository-wide summary policy.

The one consolidated gate (the sub-gates were never run individually) was run twice against the rewritten file, with an identical result on both runs; the authoritative record is the gate's own JSON in the verification pass.

- `slice-advancement` (the ONE consolidated gate, run twice against the rewritten file with an identical result; the sub-gates were never run individually), `--slice-id=TR-S1-db` — **PASS**, `pass: true`, 4/4 sub-gates green, severity TRIVIAL, `failedGates: []`, `erroredGates: []`, `timedOutGates: []`, `gateCount: 4`; `gatesRun`: `plan-sync`, `step-packet`, `plan-slice-quality`, `plan-command-lint`; `fixHint` "All 4 gates passed for slice TR-S1-db (TRIVIAL)."
- `validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` — **PASS**, 0 errors, 0 warnings.
- `npm run plans:stale-wip:gate` — **PASS**, `pass: true`, `stalePlans: []`, `plansChecked: 7`.
- `parsePlanYamlBlock` re-read of the shipped file — **PASS**, 5 YAML blocks, 12 slices, 37 h, 13 slice criteria, 0 malformed `skills` / `dependencies` / `files_to_change` / criterion entries.
- `npx prettier --check plans/telemetry-repair.plans.md` — **PASS**, the shipped tracker is prettier-clean under the repository `singleQuote` config.| `npx prettier --check plans/telemetry-repair.plans.md` | PASS | the shipped tracker is prettier-clean under the repository `singleQuote` config |

**No green light is granted by this author pass.** The verdict above is a structural conformance check of the authored packet, not a permission to execute. A fresh `01-planning` verification instance must re-run the one consolidated gate and record `green-light: true` in `## Latest validation evidence` of the tracker before any `04-implementing` dispatch; until then no slice may run and the NeatRacing `P5-S30-repin` boundary stays paused and undispatched.

## Slice summaries

### TR-S1-db — The caller's database path wins over the ambient TURSO_* value and resolves independently of the launch CWD

```yaml
slice_summary:
  slice_id: TR-S1-db
  outcome: pass
  decisions:
    - The caller's explicit databasePath wins over any ambient TURSO_* value, and a relative path is anchored to the repository root by the resolver (repoRoot/defaultDatabasePath from rag-index/init-schema.mjs), so the resolved URL is CWD-independent; repository-relativity is a property of the resolver, never of the tracked MCP config strings.
    - syncUrl is attached only on an explicit sync request, and that clause is observable only through the ESM direct test (the jest:base project cannot stub @libsql/client), which is why that file sits inside this slice's own files_to_change.
    - The `file:`-URL resolved shape stays implementation-defined - the added cases assert behavioural properties (file:-prefixed, repository-anchored, CWD-independent), never a transcribed literal.
    - The coverage gap was closed with 7 owner-local characterization cases (A1-A6 + B1) - 215 insertions / 1 deletion in scripts/mcp-semantic/tools/cortex-db.direct.test.mjs, zero production bytes, zero files outside the slice's own files_to_change, and AC-01A's red-then-green ordering preserved.
    - The ambient TURSO_* failure and the coverage/coverage-exemptions.json tooling error were not absorbed into this slice - the first belongs to the sibling slice TR-S1-gate, the second is unowned and routed to 00-helping.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carries context_tokens_delivered = null); it is reported as null, never as 0.
    - The ledger artefact was not written at the closure instant - the sanctioned writer refused (exit 1) because the measured path emitted a reason-less unavailable token counter, so the missing artefact was a writer defect and not a slice defect. Superseded after the fact = the writer was repaired (the token counter's reason is now derived from the token count's own availability) and the closure was retried without a re-dispatch, so the artefact is now written - see '## Slice ledger blocks' for the resolution record and the telemetry_ledger block at the end of this file.
  duration_ms: 426784
  context_tokens: null
  tool_executions: 1490
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S1-db closure record with the four-category lean telemetry review
    - scripts/mcp-semantic/tools/cortex-db.direct.test.mjs - 38 it() blocks, the 7 characterization cases A1-A6 + B1
    - scripts/mcp-semantic/tools/cortex-db.test.ts - 5 cases - the 2 red-first cases, the 2 green guards and readChunk
    - gate id code-coverage - pass true, failedFiles [], metrics 100/100/100/100 (direct invocation; the consolidated path is masked by the exemptions defect)
    - gate id slice-ledger - the writer refusal and its repair are recorded in '## Slice ledger blocks'; the gate now reports pass true, failures [], checked 1, verdict VERIFIED for TR-S1-db (re-measured after the repair)
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (1465 completed, 25 failed, 32 sessions observed; bucket mix read 456 / search 396 / exec 351 / other 222 / edit 65)
```

### TR-S1-gate — The gate child inherits no ambient TURSO_* variable

```yaml
slice_summary:
  slice_id: TR-S1-gate
  outcome: pass
  decisions:
    - The gate child is spawned with an explicit sanitized environment - every ambient entry is copied verbatim (PATH, SystemRoot, PATHEXT, COMSPEC, TEMP, HOME, NODE_*), every case-insensitive TURSO_* key is dropped, and undefined values are skipped; the sanitization is gate-relay-local, not end-to-end.
    - The smoke gate resolves the repository-anchored local replica through resolveExplicitDatabasePath and treats undefined, the empty string and any truthy non-string override as absent, so the ambient TURSO_DATABASE_URL is never consulted.
    - The slice's write set is exactly its three files_to_change, and the owner-local companion cortex-mcp-smoke.test.mjs is byte-unchanged.
    - The security-reviewer's two non-blocking nits were closed in-slice, and the new case was proven red (1 failed / 28 passed) before it was restored green.
    - The pre-existing ambient-TURSO_SYNC_URL failure in cortex-db.direct.test.mjs and the code-coverage exemptions error were not absorbed into this slice - the first belongs to an owned follow-up slice and TR-S1-db was not re-opened, the second is unowned and routed to 00-helping.
    - The residual coverage shortfall on neataptic-gate-mcp.mjs (95.12 lines and statements, 93.75 branches) is pre-existing and lies entirely outside this slice's two diff hunks, while the slice's own new code is at 100 % statements, functions and branches; no coverage work was performed or is owed by this slice.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carries context_tokens_delivered = null); it is reported as null, never as 0.
    - The ledger artefact was written at this closure instant by the repaired writer - no retry, no re-dispatch - and the writer removed the transient dispatch record itself.
    - RISK N5 (the facade spawn path still hands the ambient environment to a child) stays open and is routed to 00-helping; the two allow-listed commands whose duration the slice's recorded evidence does not carry are recorded as null, never 0 and never borrowed from another slice's measurement.
  duration_ms: 210055
  context_tokens: null
  tool_executions: 600
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S1-gate closure record with the four-category lean telemetry review
    - scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs - 29 it() blocks, the 8 new contract cases (2 sanitizer units, 2 spawn-env, 4 smoke-isolation)
    - scripts/agent-customization/gates/cortex-mcp-smoke.mjs - resolveExplicitDatabasePath and the repository-anchored local-replica resolution
    - gate id slice-advancement - pass true, severity FULL, gatesRun 7, failedGates [], erroredGates [code-coverage] (the pre-existing exemptions tooling defect)
    - gate id cortex-index - pass true, index_fresh true, 9/9 families fresh, empty stalePaths, measured under the ambient posture
    - gate id code-coverage - the sanctioned direct invocation - cortex-mcp-smoke.mjs 100/100/100/100 and neataptic-gate-mcp.mjs 95.12/95.12/100/93.75 with every uncovered line outside both diff hunks
    - gate id slice-ledger - the TR-S1-gate telemetry_ledger block at the end of this file, written by the repaired writer at this closure instant
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (593 completed, 7 failed, 12 sessions observed; bucket mix read 182 / search 186 / exec 126 / other 77 / edit 29)
```

### TR-S1-config — The tracked MCP configuration names the active lane

```yaml
slice_summary:
  slice_id: TR-S1-config
  outcome: pass
  decisions:
    - The tracked MCP configuration binds the active lane - all four `--plan=` bindings (two in `.mcp.json`, two in `.vscode/mcp.json`) name `plans/telemetry-repair.plans.md` - and the dead `plans/mcp-active-binding.plans.md` reference is removed from both files; the root file's previous binding to the paused NeatRacing lane is gone as well.
    - `TURSO_AUTH_TOKEN` and `TURSO_SYNC_URL` stay the empty string in both files, and the slice asserts no repository-relativity of the DB URL - that property belongs to the resolver and is proved by `TR-S1-db`, which owns it and is not re-opened.
    - The write set is exactly the two tracked JSON config files, and the parsed-structure diff proves exactly four leaf changes, all of them the `--plan=` binding; every other leaf - all `command` entries, all remaining `args`, `agent.maxConcurrentAgents` and the whole `cortex` `env` block - is identical, so no key was added, removed or renamed.
    - AC-01C has no automated test - the three allow-listed commands exercise the resolver and the gate code, not the MCP JSON - so the parsed-structure diff is the substitute evidence; no test file is in this slice's write set and authoring one would widen the slice, so none was authored.
    - 'The `code-coverage` leg''s tooling error (the git-ignored, absent `coverage/coverage-exemptions.json` hard-coded at `slice-advancement.gate.mjs:320`) is not a content failure and not a loop-back trigger - the same gate run directly reports `pass: true` and `targetFiles: []` because the write set is two JSON config files with no executable source; the defect stays unowned and routed to 00-helping.'
    - The stale `## Handoff query` prose - that the tracked MCP files "still bind the PAUSED NeatRacing lane" and "still name the non-existent plans/mcp-active-binding.plans.md" - was false as of this slice's diff; the green-validation instance disclosed it as its observation (ii) and did not patch it, so the closure instance removed it and refreshed the handoff for `TR-S1-lane` without expanding that slice's files_to_change or its criterion.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carries context_tokens_delivered = null); it is reported as null, never as 0.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - no retry, no re-dispatch - and the writer removed the transient dispatch record itself.
    - The three allow-listed commands' durations are recorded as null - not 0 and not borrowed - because the recorded green evidence carries counts but no per-command duration.
  duration_ms: 172744
  context_tokens: null
  tool_executions: 181
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S1-config closure record with the four-category lean telemetry review
    - .mcp.json - the parsed-structure diff, exactly two leaf changes (the two `--plan=` bindings), with the dead mcp-active-binding reference removed
    - .vscode/mcp.json - the parsed-structure diff, exactly two leaf changes (the two `--plan=` bindings), with the paused NeatRacing binding removed
    - gate id slice-advancement - pass true, severity FULL, gatesRun 7, failedGates [], erroredGates [code-coverage] (the pre-existing exemptions tooling defect)
    - gate id code-coverage - the sanctioned direct invocation - pass true, targetFiles [], "No coverage-relevant source files changed"
    - gate id slice-validator - SC-01 through SC-10 all pass, TASK_STATUS SUCCESS
    - gate id slice-ledger - the TR-S1-config telemetry_ledger block at the end of this file, written by the sanctioned writer at this closure instant
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (177 completed, 4 failed, 6 sessions observed; bucket mix read 44 / search 40 / exec 46 / other 36 / edit 15)
```

### TR-S1-lane — The competing lane is paused by this plan and the Single Active WIP rule is restored

```yaml
slice_summary:
  slice_id: TR-S1-lane
  outcome: pass
  decisions:
    - The competing lane plans/cortex-plan-first-retrieval.plans.md was paused at the plan level (the `**Status:**` token flipped [WIP] to [PLANNED]) and at the phase level (the Phase-2 heading and the phase packet `status` token), with every other byte preserved - the diff is exactly 3 status-token deletions plus 4 additive annotation lines, and every historical `[WIP]` prose inside that tracker is preserved verbatim and not retracted.
    - The step level was discharged by an explicit annotation - the PAUSE ACT block - because the competing lane has no live step-level `[WIP]` token (Steps 04, 05, 06 and 07 are `[DONE]`), and a completed step is never re-opened by a pause, so the historical PHASE-2-is-WIP sentences stay preserved and are explicitly superseded by that annotation.
    - The demotion is attributed at four sites to both this plan and slice TR-S1-lane - the competing tracker's status line, its PAUSE ACT annotation, its handoff annotation and the Cortex registration entries in plans/README.md and plans/Roadmap.md - an owned, attributable act, never a silent demotion; the tracker stays registered and named with its trigger phrases intact, and it is not closed and not archived.
    - plans/README.md and plans/Roadmap.md name this plan the single active `[WIP]` lane, with the competing Cortex lane and the NeatRacing lane both named paused behind it; the shape descriptor is `13 slices - 39 h`, and the six-field counter is named `tool_executions`, never `tool_calls`.
    - The active-slice token, which named the three already-closed slices with TR-S1-lane active, was corrected at this closure to name TR-S1-lane [DONE] and TR-S1-green as the active slice.
    - The write set is exactly the slice's three `files_to_change` (plans/cortex-plan-first-retrieval.plans.md, plans/README.md, plans/Roadmap.md); the Tier-3 slice-validator measured that every other dirty worktree file predates the slice window, so there is no out-of-scope write.
    - The three allow-listed commands were run - the first two exit 0 (5/5 and 32/32); the third failed on its first run (1 failed, 37 passed) under the ambient TURSO_* contamination and passed 38/38 on the re-run with the four TURSO_* variables cleared.
    - The one failing case is the pre-existing, unmodified "honors environment variables when building a client" case owned by TR-S1-db, which is not re-opened; this slice's diff is markdown-only in three plans/*.md files and touches no code path in that test, so the ambient failure is the documented ambient class and not a TR-S1-lane defect.
    - Gate evidence - the consolidated slice-advancement gate, plan-sync validation for both trackers, npm run plans:stale-wip:gate and the Tier-3 slice-validator all passed; the slice-ledger gate reported checked 3 and in_scope [TR-S1-db, TR-S1-gate, TR-S1-config] because TR-S1-lane was not yet [DONE], so its own ledger block was owed at this closure.
    - The Step-01 roll-up - the Step 01 flip to [DONE], the companion-log compression and the step-level four-category lean telemetry review - belongs to TR-S1-green and was not done by this slice; this slice closed only its own lane act, and no phase or plan was closed or archived by it.
    - Two stale active-frontier prose items were corrected at this closure and are recorded in the tracker - the plan header's claim that two plans hold a top-level [WIP] today (that window is closed by this slice's act) and the Phase-1 progression rule's wrong pre-hoist slice id TR-S2-lane (the hoisted id is TR-S1-lane).
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carries context_tokens_delivered = null); it is reported as null, never as 0.
    - The ledger artefact for this slice was written at this closure instant by the sanctioned writer on the first attempt - no retry, no re-dispatch - and the writer removed the transient dispatch record itself.
  duration_ms: 160395
  context_tokens: null
  tool_executions: 418
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S1-lane implementation record and this closure record with the four-category lean telemetry review
    - plans/telemetry-repair.logs.md - the '## Slice summaries' section, this fourth six-field slice_summary block, and the TR-S1-lane telemetry_ledger block at the end of this file
    - plans/cortex-plan-first-retrieval.plans.md - the paused status line, the Phase-2 heading and phase packet, the PAUSE ACT annotation and the handoff annotation
    - plans/README.md - the single active [WIP] lane header, the Telemetry entry with the 13 slices / 39 h shape descriptor, and the Cortex entry naming the pause
    - plans/Roadmap.md - the same two registration surfaces, the Telemetry entry and the competing-lane pause clause
    - logs/slice-ledger/dispatch/telemetry-repair__TR-S1-lane.json - the dispatch record carrying context_tokens_delivered = null and the monotonic base for the closure measurement (removed by the writer at this closure instant)
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (412 completed, 6 failed, 8 sessions observed; bucket mix read 130 / search 110 / exec 86 / other 49 / edit 43)
    - gate id slice-advancement - pass true, severity TRIVIAL, gatesRun 4, failedGates [], erroredGates []
    - gate id slice-ledger - pass true, checked 3, in_scope [TR-S1-db, TR-S1-gate, TR-S1-config], verdict VERIFIED at the implementing pass, this slice's own block owed at closure
    - gate id cortex-index - pass true, index_fresh true, 9 of 9 families fresh, empty stalePaths, measured after the RAG rebuild
    - gate id stale-wip-plans - pass true, stalePlans [], plansChecked 7
    - gate id slice-validator - SC-01 through SC-10 all pass, the measured write set equals files_to_change exactly and AC-01E is met clause by clause
    - node scripts/agent-customization/validate-plan-sync.mjs - PASS, 0 errors, 0 warnings, run against plans/telemetry-repair.plans.md and against plans/cortex-plan-first-retrieval.plans.md
```

### TR-S1-green — The R1 wave is green and summarised

```yaml
slice_summary:
  slice_id: TR-S1-green
  outcome: pass
  decisions:
    - The Step-01 roll-up is owned and discharged by this slice - the four Step-01 slices carry their six-field summaries, this fifth block closes the wave, Step 01 is flipped to [DONE] and Step 02 is opened at its first slice.
    - The three allow-listed commands are green under the plan's canonical posture, with the four ambient TURSO_* variables cleared in the same invocation.
    - The ambient-class failure is pre-existing and environment-induced, not a regression - the third command failed on its first run under the inherited TURSO_* variables, and the HEAD baseline (HEAD's own cortex-db.mjs with HEAD's own cortex-db.direct.test.mjs) failed 30 of 30 under the same posture, so the active change reduced the failure surface from 30 failures to one.
    - The trigger was isolated at the line level - resolveEffectiveSyncConfig attaches the ambient TURSO_SYNC_URL only on the no-explicit-path branch and getTursoClient hands it to the native embedded-replica client; a probe with only the ambient sync URL present reproduced the identical OS error 123, while the probe with the four variables cleared passed 38 of 38.
    - The pre-existing case is not re-opened - TR-S1-db owns scripts/mcp-semantic/tools/cortex-db.direct.test.mjs and AC-01A's syncUrl clause is scoped to the explicit-path branch, which the code satisfies - so the ambient red run is recorded as an observation, not absorbed into this slice.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - exit 0, measurement_state MEASURED, otel_state NO-DATA, no retry and no re-dispatch - and the writer removed the transient dispatch record itself.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carries context_tokens_delivered = null); it is reported as null, never as 0.
    - The Step-01 packet is compressed into this log under the Step compression records section, with the byte and line accounting recorded and every Step-01 boundary still recoverable from the five summaries and the five ledger blocks.
    - The step-level four-category lean telemetry review is recorded in the same section, and this is the first Step-01 ledger to carry the real measured per-command durations rather than the null that the four earlier blocks record.
    - No subagent was dispatched and no unrelated gate was run; the closure used the three allow-listed commands and validate-plan-sync.
  duration_ms: 393709
  context_tokens: null
  tool_executions: 160
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S1-green closure record with the four-category lean telemetry review and the Step-01 [DONE] flip
    - plans/telemetry-repair.logs.md - the '## Slice summaries' section, this fifth six-field slice_summary block, the '## Step compression records' section and the five telemetry_ledger blocks in the appended region at the end of this file
    - npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts - PASS 5 of 5, 10751 ms, the four ambient TURSO_* variables cleared
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs - PASS 32 of 32, 2643 ms, the same cleared posture
    - npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs - PASS 38 of 38, 2514 ms, the same cleared posture - the ambient run of this command failed 1 of 38 with the native libsql OS error 123 and is recorded as a pre-existing environment-induced class
    - scripts/mcp-semantic/tools/cortex-db.mjs - resolveEffectiveSyncConfig and getTursoClient, the two functions the ambient-class failure was isolated to
    - gate id slice-advancement - the one consolidated gate, run with --slice-id=TR-S1-green --changed-files=plans/telemetry-repair.logs.md,plans/telemetry-repair.plans.md --plan=plans/telemetry-repair.plans.md
    - gate id slice-ledger - pass true, checked 5, in_scope [TR-S1-db, TR-S1-gate, TR-S1-config, TR-S1-lane, TR-S1-green], failures [], verdict VERIFIED
    - gate id cortex-index - pass true, index_fresh true, 9 of 9 families fresh, empty stalePaths, measured after the post-write RAG rebuild
    - gate id stale-wip-plans - pass true, stalePlans [], plansChecked 7
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (157 completed, 3 failed, 4 sessions observed; bucket mix read 45 / search 56 / exec 28 / other 18 / edit 13)
```

### TR-S2-measure — The measurement posture names the real cause

```yaml
slice_summary:
  slice_id: TR-S2-measure
  outcome: pass
  decisions:
    - The slice is closed as `pass` - all four allow-listed commands exited 0 and all three clauses of AC-02A are verified in code and in test by the green-validation instance, whose entry is recorded in the plan's Latest validation evidence. The closure act is the orchestrator's - the status flip, this six-field summary and the ledger block - and the green-validation instance changed no status token, wrote no summary and wrote no ledger block.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - exit 0, `measurement_state` MEASURED, `otel_state` NO-DATA, no retry and no re-dispatch - and the writer removed the transient dispatch record itself, with 13 sibling dispatch records inspected and 0 pruned.
    - The delivered context-token count is unavailable with the reason `delivered_token_count_unavailable` - the dispatch record carries `context_tokens_delivered` as null - so it is reported as null, never as 0, and the reason rides in `decisions` because the six-field shape has no dedicated reason key.
    - The four per-command durations in the ledger's validation block are carried from the green-validation entry, not re-measured by this closure - the closure re-ran no test, lint, build, coverage or type-check command.
    - The green content checks and the documented runner/gate tooling failures are kept separate - the `shared-validation` Jest-routing defect and the `code-coverage` exemptions defect are tooling, are not defects of this slice, stay routed to `00-helping`, and are not counted as slice failures.
    - The 14 failed tool-execution outcomes out of 1201 records in the dispatch window are session tool-call failures, not validation failures - the four allow-listed commands and the `slice-ledger` gate are green.
    - The slice-summary attribution key stays open - `slice_id` rides alongside the six content fields pending `TR-S2-ledger`'s ratification of AC-02F - and the counter stays named `tool_executions`, never `tool_calls`.
    - No subagent was dispatched and no unrelated gate was run; the closure used the one consolidated `slice-advancement` gate, the `slice-ledger` gate, `validate-plan-sync`, `stale-wip-plans` and the post-write RAG pair only.
    - The next slice is `TR-S2-models` - AC-02B, three files, `parallelizable`, disjoint from this slice's write set - and the refreshed handoff query names it.
  duration_ms: 143770
  context_tokens: null
  tool_executions: 1201
  evidence:
    - plans/telemetry-repair.plans.md - the Latest validation evidence section, the TR-S2-measure closure record with the four-category lean telemetry review and the TR-S2-models [WIP] flip
    - plans/telemetry-repair.logs.md - the Slice summaries section, this sixth six-field slice_summary block, and the sixth telemetry_ledger block in the appended region at the end of this file
    - node --test scripts/agent-customization/mcp/__tests__/mcp.red.test.mjs - PASS 14 of 14, about 196 ms, the six AC-02A cases, the four ambient TURSO_* variables cleared in the same invocation
    - npm run jest:base -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.test.ts - PASS 90 of 90, 15.5 s, the same cleared posture
    - npm run jest:base -- --runTestsByPath src/observability/telemetry/telemetry.exporter.test.ts - PASS 27 of 27, 4.9 s, the same cleared posture
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs - PASS 43 of 43, 2.5 s, the same cleared posture - the sibling slice's own file, green unchanged
    - scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs - the three named reason tokens, the resolveUnavailableReason preference and the buildCompactSliceResponse null-not-zero emission
    - src/observability/telemetry/telemetry.exporter.test.ts - the temp-sink fixture and the isolation assertion against the real logs/telemetry sink
    - logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl, logs/telemetry/trace.jsonl - all 0 bytes, the real sink byte-for-byte untouched by the exporter fixtures
    - gate id slice-advancement - pass true, severity TRIVIAL, 4 gates run, no failed, errored or timed-out gate, run with --slice-id=TR-S2-measure --changed-files=plans/telemetry-repair.logs.md,plans/telemetry-repair.plans.md --plan=plans/telemetry-repair.plans.md
    - gate id slice-ledger - pass true, checked 6, in_scope [TR-S1-db, TR-S1-gate, TR-S1-config, TR-S1-lane, TR-S1-green, TR-S2-measure], failures [], verdict VERIFIED, vacuous false
    - gate id stale-wip-plans - pass true, stalePlans [], plansChecked 7
    - scripts/agent-customization/validate-plan-sync.mjs - PASS, 0 errors, 0 warnings, run against plans/telemetry-repair.plans.md
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (1187 completed, 14 failed, 36 sessions observed; bucket mix read 338 / search 252 / exec 506 / other 78 / edit 27)
```

### TR-S2-models — The model allow-list and the budget posture are explicit

```yaml
slice_summary:
  slice_id: TR-S2-models
  outcome: pass
  decisions:
    - The slice is closed as `pass` - both allow-listed commands exited 0 and all three clauses of AC-02B are verified in code and in test by the green-validation instance, whose entry is recorded in the plan's Latest validation evidence. The closure act is the orchestrator's - the status flip, this six-field summary and the ledger block - and the green-validation instance changed no status token, wrote no summary and wrote no ledger block.
    - Implementation provenance (DRIFT-1) - the three slice-owned files are unstaged worktree bytes with no recorded implementing lane, so the slice is closed as VERIFIED-NOT-REWRITTEN and this tracker does not claim authorship of those bytes; the diffstat measured at this closure matches the green entry exactly, and the bytes stay unstaged for their owner to commit.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - exit 0, measurement_state MEASURED, otel_state NO-DATA, no retry and no re-dispatch - and the writer removed the transient dispatch record itself, with 13 sibling dispatch records inspected and 0 pruned.
    - The delivered context-token count is unavailable with the reason `delivered_token_count_unavailable` - the dispatch record carries `context_tokens_delivered` as null - so it is reported as null, never as 0, and the reason rides in `decisions` because the six-field shape has no dedicated reason key.
    - The per-command durations in the ledger's validation block are carried from the green-validation entry, not re-measured by this closure - the closure re-ran no test, lint, build, coverage or type-check command; only the Jest command carries a recorded duration (2807 ms), and the strict frontmatter validator and the supplementary skill-frontmatter validator carry duration_ms null, never 0 and never borrowed from another slice.
    - The green content checks and the documented runner/gate tooling failures are kept separate - the code-coverage exemptions defect is tooling, is not a defect of this slice, stays routed to 00-helping, and is not counted as a slice failure.
    - The 8 failed tool-execution outcomes out of 597 records in the dispatch window are session tool-call failures, not validation failures - both allow-listed commands are green.
    - The slice-summary attribution key stays open - `slice_id` rides alongside the six content fields pending `TR-S2-ledger`'s ratification of AC-02F - and the counter stays named `tool_executions`, never `tool_calls`.
    - No subagent was dispatched and no unrelated gate was run; the closure used the one consolidated `slice-advancement` gate, the `slice-ledger` gate, `validate-plan-sync`, `stale-wip-plans` and the post-write RAG pair only.
    - The next slice is `TR-S2-ledger` - AC-02C and AC-02D, three files (slice-ledger.gate.mjs, slice-ledger.gate.test.mjs and the tracker-handoff SKILL.md) - and the refreshed handoff query names it.
  duration_ms: 150210
  context_tokens: null
  tool_executions: 597
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence', the TR-S2-models closure record with the four-category lean telemetry review and the TR-S2-ledger [WIP] flip
    - plans/telemetry-repair.logs.md - the '## Slice summaries' section, this seventh six-field slice_summary block, and the seventh telemetry_ledger block in the appended region at the end of this file
    - node scripts/agent-customization/validate-agent-frontmatter.mjs --json --strict - PASS, exit 0, ok true, 0 errors, 0 warnings, the strict single-model posture check over the slice-owned validator
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-agent-frontmatter.test.mjs - PASS 15 of 15, 2807 ms, the four ambient TURSO_* variables cleared in the same invocation, includes the validate-agent-frontmatter single-model posture suite
    - node scripts/agent-customization/validate-skill-frontmatter.mjs --json --strict - PASS, exit 0, 0 errors, 0 warnings, the supplementary read-only check over the slice-owned SKILL.md
    - scripts/agent-customization/validate-agent-frontmatter.mjs - line 116 the APPROVED_AGENT_MODEL constant minimax-m3.1-flash:cloud and line 117 the strictAllowedModels set - AC-02B clause (a)
    - scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs - lines 736 to 742 the null-not-zero token emission and lines 661 to 681 the resolveUnavailableReason preference - AC-02B clause (b)
    - .github/skills/model-routing-and-budget/SKILL.md - the single-model pool section and the Budget Posture section naming all nine payload-shaping caps and no agent-spend ceiling - AC-02B clause (c)
    - git status --porcelain and git diff --stat - the three slice-owned files are each modified and unstaged, and the diffstat matches the green entry exactly - the DRIFT-1 implementation provenance
    - gate id slice-advancement - pass true, severity FULL, 7 gates run, no failed gate, the errored code-coverage leg is the known exemptions tooling defect
    - gate id slice-ledger - pass true, checked 7, in_scope [TR-S1-db, TR-S1-gate, TR-S1-config, TR-S1-lane, TR-S1-green, TR-S2-measure, TR-S2-models], failures [], verdict VERIFIED, vacuous false
    - gate id stale-wip-plans - pass true, stalePlans [], plansChecked 7
    - scripts/agent-customization/validate-plan-sync.mjs - PASS, 0 errors, 0 warnings, run against plans/telemetry-repair.plans.md
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter (589 completed, 8 failed, 17 sessions observed; bucket mix read 157 / search 194 / exec 112 / other 84 / edit 50)
```

### TR-S2-ledger — The ledger gate refuses a vacuous green verdict and enforces the summary contract

```yaml
slice_summary:
  slice_id: TR-S2-ledger
  outcome: pass
  decisions:
    - The slice is closed as `pass` - the four allow-listed commands of the Step-02 packet each exited 0, and the three corrected rules of AC-02C are present on disk and covered by the slice's own green test file.
    - Fix iteration 2 is the closing iteration - the earlier fix-loop marker for TR-S2-ledger iteration 1 with status=failed is superseded by the iteration 2 marker with status=passed - and every REQUEST_CHANGES finding it carried is satisfied by the bytes now on disk.
    - The three corrected rules are on disk - a measured 0 is accepted for `context_tokens`, a `decisions` list must be non-empty with every entry a non-empty string, and the summary opt-in fires only on a real heading outside every fenced code block.
    - Implementation provenance (DRIFT-1) - the four slice-owned files are unstaged worktree bytes with no recorded implementing lane, so the slice is closed as VERIFIED-NOT-REWRITTEN and this tracker does not claim authorship of those bytes; the bytes stay unstaged for their owner to commit.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - exit 0, measurement_state MEASURED, otel_state NO-DATA, no retry and no re-dispatch - and the writer removed the transient dispatch record itself, with 12 sibling dispatch records inspected and 0 pruned.
    - The delivered context-token count is unavailable with the reason `delivered_token_count_unavailable` - the dispatch record carries `context_tokens_delivered` as null - so the `context_tokens` counter is reported as null, never as 0, and the reason rides in `decisions` because the six-field shape has no dedicated reason key.
    - The four validation durations are measured and not carried - this tracker carries no 05-green-testing entry for TR-S2-ledger iteration 2, so this closure ran the four allow-listed commands directly and recorded their real durations of 4329 ms, 117 ms, 152 ms and 700 ms, and no other test, build, lint, coverage or type-check command.
    - The 7 failed tool-execution outcomes out of the 553 records in the dispatch window are session tool-call failures, not validation failures - all four validation results are `passed` and the slice-ledger gate reports zero failures.
    - The `slice-ledger` gate's `checked` count tracks the DONE set and therefore rises as slices close - 7 before this closure and 8 after it - so an earlier closure's lower count is a scope fact and not a defect.
    - The tooling defect stays separate - the code-coverage exemptions defect is tooling, is not a defect of this slice, stays routed to 00-helping, and is not counted as a slice failure.
    - The summary attribution key stays open - `slice_id` rides alongside the six content fields pending AC-02F - and the counter stays named `tool_executions`, never `tool_calls`.
    - No subagent was dispatched and no unrelated gate was run; the closure used the one consolidated `slice-advancement` gate, the `slice-ledger` gate, `stale-wip-plans` and the post-write RAG pair only.
    - The next slice is `TR-S2-pointers` - the pointer surfaces that name the active lane - and the refreshed handoff query names it.
  duration_ms: 157092
  context_tokens: null
  tool_executions: 553
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' closure entry for TR-S2-ledger carrying the fix-loop iteration 2 marker, the four-category lean telemetry review and the TR-S2-pointers [WIP] flip
    - plans/telemetry-repair.logs.md - the '## Slice summaries' section, this eighth six-field slice_summary block, and the eighth telemetry_ledger block in the appended region at the end of this file
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs - PASS 76 of 76, 4329 ms, the four ambient TURSO_* variables cleared in the same invocation, including the four corrected cases for a measured 0, an empty decisions list, an unnamed null counter and a heading inside a fenced code block
    - node scripts/agent-customization/gates/slice-ledger.gate.mjs --plan=plans/telemetry-repair.plans.md --json - PASS, exit 0, pass true, checked 7, failures [], verdict VERIFIED, summary_contract enforced, summary_blocks 7, summaries_checked 7
    - node scripts/agent-customization/validate-skill-frontmatter.mjs --json --strict - PASS, exit 0, parseIssues []
    - npm run agents:routing-table:gate - PASS, exit 0, expectedHash equals currentHash at 1194f771cf24e303b931bb9e5d84dce1697ba5a057ec18569a522b58225d521c, matchesExpectedBody true, 107 source files, 39 agents, 68 skills
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - lines 540 the measured 0 accepted as context_tokens, lines 560 to 571 the non-empty decisions rule and the named null counter rule, and lines 369 to 427 the fence-aware opt-in - the three corrected rules of AC-02C
    - .github/skills/tracker-handoff/SKILL.md - the published six-field contract with the superseded wording about an empty list and about a refused 0 deleted in the same step
    - .github/agent-skill-routing-table.md - the regenerated table whose source-hash changed because the published skill body feeds it - never hand-edited
    - git status --porcelain and git diff --stat - the four slice-owned files are modified and unstaged - the DRIFT-1 implementation provenance
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 553 total, 546 completed, 7 failed, 11 sessions observed, bucket mix read 169 / search 140 / exec 101 / other 81 / edit 62
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the eighth telemetry_ledger block and removed the transient dispatch record
```

### TR-S2-pointers — The NeatRacing resume pointer names a slice that exists

```yaml
slice_summary:
  slice_id: TR-S2-pointers
  outcome: pass
  decisions:
    - The slice is closed as `pass` - every clause of AC-02E is verified against the live bytes of `plans/neatracing-voxel-racer.plans.md` - the seven `TR-S1-red` occurrences are re-pointed at `TR-S1-db`, the stale shape descriptors are corrected, the `TR-S4-*` resume family is corrected, and the pause stays in force.
    - The measured pointer repair matches the plan's own recorded counts exactly - 7 occurrences of `TR-S1-db` at lines 109, 496, 791, 795, 1431, 1435 and 1452, which are the seven sites the plan's own B6 entry named, and 0 occurrences of `TR-S1-red`.
    - The stale shape descriptors are gone - 0 occurrences of `ONE PHASE`, `FOUR STEPS` or `SIXTEEN SLICES` and 3 occurrences of the shipped `2 PHASES, 3 STEPS, 13 SLICES` - and the non-existent `TR-S4-*` resume family is corrected to `TR-S1-*`, `TR-S2-*` and `TR-S3-*`, with 0 occurrences of `TR-S4-` left.
    - The resume instruction reads the active slice from the plan instead of a stale literal - each of the seven sites carries the `READ IT FROM THE PLAN ITSELF` wording and names `TR-S1-db`, a slice that exists in `plans/telemetry-repair.plans.md`.
    - The pause is still in force and `P5-S30-repin` is still a non-dispatchable boundary marker - the plan top-level `**Status:**` is `[PLANNED]`, the PHASE-5 YAML `status` is `[PLANNED]`, the STEP-30 packet `status` is `[PLANNED]`, the `P5-S30-repin` slice `status` is `[PLANNED]`, and the packet's `green_light` field still reads `NOT GRANTED`.
    - Implementation provenance (DRIFT-1) - the deliverable byte is unstaged worktree bytes with no recorded implementing lane, so the slice is closed as VERIFIED-NOT-REWRITTEN and this tracker does not claim authorship of it; `git status --porcelain` reports ` M` for `plans/neatracing-voxel-racer.plans.md` with nothing staged, and `HEAD` still holds an 850-line tracker that predates the pointer text entirely, so git cannot isolate the repair bytes.
    - The delivered context-token count is unavailable with the reason `delivered_token_count_unavailable` - the dispatch record carries `context_tokens_delivered` as null - so `context_tokens` is reported as null, never as 0, and the reason rides in `decisions` because the six-field shape has no dedicated reason key.
    - The ledger artefact was written at this closure instant by the sanctioned writer on the first attempt - exit 0, `measurement_state` MEASURED, `otel_state` NO-DATA, no retry and no re-dispatch - and the writer removed the transient dispatch record `logs/slice-ledger/dispatch/telemetry-repair__TR-S2-pointers.json` itself, with 14 sibling dispatch records inspected and 0 pruned.
    - The slice owns no test command and no fixture - its write set is one markdown file - so its validation is the one consolidated `slice-advancement` gate over that file, the `slice-ledger` gate, `stale-wip-plans` and `convergence-tracker`, all four green, and no jest, tsc, build, lint or coverage command was run.
    - The 46 tool-execution outcomes in the slice dispatch window are all completed with 0 failed, over 2 sessions - a smaller window than every earlier closure's because the slice wrote one markdown file and no code.
    - The `slice-ledger` gate's `checked` count tracks the DONE set and therefore rises as slices close - 8 before this closure and 9 after it - so an earlier closure's lower count is a scope fact and not a defect.
    - The NeatRacing log copy is deliberately out of scope - `plans/neatracing-voxel-racer.logs.md` still carries 2 `TR-S1-red` occurrences together with the stale `ONE PHASE, FOUR STEPS, SIXTEEN SLICES` descriptor - and the two write sets stay disjoint, because `TR-S3-compact` owns that file under AC-03B while `TR-S2-pointers` owns only the plan file.
    - The stale registration surfaces stay owned by `01-planning` - `plans/README.md:7` and `plans/Roadmap.md:26` still name `TR-S1-green`, `Step 01 [WIP]` and the stale `tool calls` counter name - because no slice owns those two files and this closure's write set is the companion log and the plan only.
    - No subagent was dispatched and no unrelated gate was run; the closure used the one consolidated `slice-advancement` gate, the `slice-ledger` gate, `stale-wip-plans`, `convergence-tracker` and the post-write RAG pair only.
    - The next slice is `TR-S2-green` - the R2, R4, R3, R7 and pointer roll-up under AC-02F, which owns the Step-02 compression into the companion log and the step-level four-category lean telemetry review - and the refreshed handoff query names it.
  duration_ms: 1193071
  context_tokens: null
  tool_executions: 46
  evidence:
    - plans/telemetry-repair.plans.md - the `## Latest validation evidence` closure entry for TR-S2-pointers carrying the four-category lean telemetry review and the TR-S2-green [WIP] flip
    - plans/telemetry-repair.logs.md - the `## Slice summaries` section, this ninth six-field slice_summary block, and the ninth telemetry_ledger block in the appended region at the end of this file
    - plans/neatracing-voxel-racer.plans.md - lines 109, 496, 791, 795, 1431, 1435 and 1452 carry the re-pointed `TR-S1-db` token and the `READ IT FROM THE PLAN ITSELF` instruction - AC-02E clause (a)
    - plans/neatracing-voxel-racer.plans.md - line 3 the plan top-level `**Status:**` `[PLANNED]`, line 295 the PHASE-5 YAML `status` `[PLANNED]`, line 495 the STEP-30 packet `status` `[PLANNED]`, line 580 the `P5-S30-repin` slice `status` `[PLANNED]` and line 833 `green_light` `NOT GRANTED` - AC-02E clause (d)
    - plans/neatracing-voxel-racer.plans.md - the shipped shape descriptor `2 PHASES, 3 STEPS, 13 SLICES` at lines 109, 791 and 1431, with zero occurrences of the stale `ONE PHASE`, `FOUR STEPS`, `SIXTEEN SLICES` or `TR-S4-` forms - AC-02E clauses (b) and (c)
    - node scripts/agent-customization/gates/slice-advancement.gate.mjs --slice-id=TR-S2-pointers --changed-files=plans/neatracing-voxel-racer.plans.md --plan=plans/telemetry-repair.plans.md --json - PASS, exit 0, 2784 ms, severity TRIVIAL, 4 of 4 content sub-gates green, failedGates [], erroredGates []
    - node scripts/agent-customization/gates/slice-ledger.gate.mjs --plan=plans/telemetry-repair.plans.md --json - PASS, exit 0, 105 ms, pass true, checked 8, failures [], verdict VERIFIED, summary_contract enforced, summary_blocks 8, summaries_checked 8 - the pre-write measurement
    - node scripts/agent-customization/gates/stale-wip-plans.gate.mjs --json - PASS, exit 0, 103 ms, stalePlans [], plansChecked 7, plansFound 7
    - node scripts/agent-customization/gates/convergence-tracker.gate.mjs --plan=plans/telemetry-repair.plans.md --slice-id=TR-S2-pointers --json - PASS, exit 0, 94 ms, iterationCount 0, status OK - no fix loop ran on this slice
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the ninth telemetry_ledger block and removed the transient dispatch record `logs/slice-ledger/dispatch/telemetry-repair__TR-S2-pointers.json`
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 46 total, 46 completed, 0 failed, 2 sessions observed, bucket mix exec 25 / edit 8 / search 8 / other 3 / read 2
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - git status --porcelain and git diff --numstat - `plans/neatracing-voxel-racer.plans.md` is modified and unstaged with 677 insertions and 172 deletions, and HEAD still holds an 850-line tracker that predates the pointer text entirely - the DRIFT-1 implementation provenance
    - plans/neatracing-voxel-racer.logs.md - lines 46475 and 46485 still carry the two out-of-scope `TR-S1-red` occurrences and the stale shape descriptor - owned by `TR-S3-compact` under AC-03B, not by this slice
```

### TR-S2-green — The R2, R4, R3, R7 and pointer wave is green and summarised

```yaml
slice_summary:
  slice_id: TR-S2-green
  outcome: pass
  decisions:
    - The write set was exactly the two markdown trackers the slice owns - plans/telemetry-repair.logs.md and plans/telemetry-repair.plans.md - with no production byte, no test byte, no skill byte, no dependency and no generated-doc byte; this closure is a tracker-only slice and it wrote a tracker-only byte set.
    - The four allow-listed commands were re-run at this closure instant under the canonical posture, each with all four ambient TURSO_* variables cleared in the same invocation, and all four are green; no coverage matrix, no build, no lint, no broad suite and no other test file was run.
    - The ledger artefact was written by the sanctioned writer at this closure instant and not by hand - exit 0 on the first attempt - and the writer removed its own transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S2-green.json and pruned 0 of the 13 sibling records it inspected.
    - The writer's --validation JSON flag still cannot carry a JSON payload through PowerShell native-argument binding, so this closure reached the writer through its exported main() over a piped ESM module with the payload passed through an environment variable - the route that worked first time, and the flag binding stays owned by 00-helping rather than the writer's measurement logic.
    - Every Step-02 slice now carries both a six-field summary and a measured telemetry ledger, so the slice-ledger gate's in-scope DONE set rises from nine to ten and the gate is not vacuous at this closure.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window, so the slice's own measurement is repo-owned and available, and the empty streams are a posture fact and not a slice defect.
    - The Step-02 detail is compressed into this log - the plan's verbose Step-02 VALIDATION_EVIDENCE narrative is replaced by concise coverage notes that point at the per-slice summary and ledger blocks, while the fix-loop markers and the fix_packet YAML block stay verbatim in the plan for the convergence-tracker gate and for durable evidence.
    - No status token was moved by any lane other than this closure - TR-S2-green, Step 02 and Phase 1 flipped to DONE here, Phase 2, Step 03 and TR-S3-settings flipped to WIP here, and the competing NeatRacing lane was not re-opened and not demoted.
  duration_ms: 183733
  context_tokens: null
  tool_executions: 156
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence' the TR-S2-green closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S3-settings as the active frontier
    - plans/telemetry-repair.logs.md - '## Slice summaries' the TR-S2-green six-field block, and '## Step compression records' the Step-02 roll-up with the step-level four-category review and the byte and line accounting
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S2-green - MEASURED, duration_ms 183733, tool_executions 156, validation 4 of 4 passed
    - node --test scripts/agent-customization/mcp/__tests__/mcp.red.test.mjs - 14 of 14 passed at 188 ms
    - npm run jest:base -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.test.ts - 90 of 90 passed at 17812 ms
    - npm run jest:base -- --runTestsByPath src/observability/telemetry/telemetry.exporter.test.ts - 27 of 27 passed at 4950 ms
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs - 76 of 76 passed at 4537 ms
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 156 total, 154 completed, 2 failed, 4 sessions observed, bucket mix exec 47 / read 39 / search 35 / other 22 / edit 13
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the tenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S2-green.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
```

### TR-S3-settings — The required-settings contract becomes tracked and reviewable

```yaml
slice_summary:
  slice_id: TR-S3-settings
  outcome: pass
  decisions:
    - The slice's write set is exactly the four files the slice owns - scripts/agent-customization/validate-vscode-settings.mjs, scripts/agent-customization/validate-vscode-settings.test.mjs, scripts/agent-customization/vscode-settings.required.json and the git-ignored operator file .vscode/settings.json - and this closure added no production byte, no test byte and no skill byte; it wrote only the two markdown trackers.
    - The focused validation is green as measured upstream by the implementing lane - the focused VS Code settings suite exited 0, including the four `the real local VS Code settings file` cases that read the real git-ignored local file and never write it; this closure did not re-run it, because 07-logging records upstream evidence and never re-runs code-level validation.
    - The one consolidated slice-advancement gate passed on both scopes - the tracker-write scope with severity TRIVIAL and 4 green sub-gates, and the slice's own four-file write set with severity FULL and 7 gates with failedGates empty - and the single errored sub-gate was code-coverage, which aborts on the absent git-ignored coverage/coverage-exemptions.json, so no coverage percentage is reported for the four owned files and it is unavailable, not owed.
    - The ledger artefact was written by the sanctioned writer at this closure instant and not by hand - exit 0 on the first attempt - and the writer removed its own transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S3-settings.json while pruning 0 of the 13 sibling records it inspected.
    - The writer's --validation JSON flag still cannot carry a JSON payload through PowerShell native-argument binding, so this closure reached the sanctioned writer through its exported main() over a piped ESM module with the payload built in JavaScript and passed through an environment variable - the route that worked first time; the flag binding stays owned by 00-helping and is not the writer's measurement logic.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window, so the slice's own measurement is repo-owned and available, and the three empty signal streams are a posture fact and not a slice defect.
    - The ledger's own usage.tool_executions.failed_executions of 5 are five session tool-execution outcomes inside the dispatch window, not validation failures - the slice's own validation block reports 1 of 1 passed and failed 0.
    - Only this closure moved a status token - TR-S3-settings flipped WIP to DONE here and TR-S3-compact flipped PLANNED to WIP here as the next frontier; STEP 03, PHASE 2 and the plan stay WIP because TR-S3-compact and TR-S3-green are still open, and the competing NeatRacing lane was neither re-opened nor demoted.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it, and no subagent was dispatched by this closure.
    - The Step-03 compaction is not open yet - Step 03 owns three slices and two remain PLANNED - so the Phase-2 and Step-03 compression stays closed and the compaction lane opens only when TR-S3-compact and TR-S3-green are both DONE.
  duration_ms: 451237
  context_tokens: null
  tool_executions: 270
  evidence:
    - plans/telemetry-repair.plans.md - '## Latest validation evidence' the TR-S3-settings closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S3-compact as the active frontier
    - plans/telemetry-repair.logs.md - '## Slice summaries' the TR-S3-settings six-field block, the eleventh block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S3-settings - MEASURED, duration_ms 451237, tool_executions 270, validation 1 of 1 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs - 38 of 38 passed at 0.334 s, measured by the implementing lane and carried by this closure
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 270 total, 265 completed, 5 failed, 7 sessions observed, bucket mix read 83 / search 68 / exec 60 / other 38 / edit 21
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the eleventh telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S3-settings.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-mcp — The shared sanitized-environment builder exists and the gate consumes it through a re-export

```yaml
slice_summary:
  slice_id: TR-S4-env-mcp
  outcome: pass
  decisions:
    - The shared builder lives in one new file, scripts/agent-customization/mcp-env.mjs, and the gate's local copy was deleted in the same slice - the TURSO_ENV_PREFIX constant and the local buildSanitizedEnv function with its JSDoc (49 lines) removed against an 8-line import and re-export - so no duplicate survives and there is no deferred cleanup.
    - The gate re-exports the same function object through `import { buildSanitizedEnv } from '../mcp-env.mjs'` plus `export { buildSanitizedEnv }`, so the identity assertion holds by construction and never by a behavioural copy.
    - The gate-local semantics are preserved exactly - every TURSO_* entry is dropped whatever its case (the comparison is made against the uppercased key because Windows environment names are case-insensitive), every other variable is kept verbatim, and undefined values are skipped so spawnSync never serialises the literal string undefined.
    - The red contract went green without a single edit to scripts/agent-customization/mcp-env.test.mjs - that file is TR-S4-env-red's write, it is not in this slice's write set, and its LastWriteTime still predates both writes of this slice, so the red home is provably unchanged.
    - The two remaining spawn surfaces were not touched - the MCP facade child in mcp/lazy-facade-core.mjs and the shell-free helper child in mcp/mcp-utils.mjs belong to TR-S4-env-facade and TR-S4-env-helper - so the ambient-family risk on those two surfaces stays open and owned, and the R8 reach stays bounded to the sites the plan names.
    - No agent was dispatched - the user forbade delegation for this slice, so no build_dispatch_packet, no subagent and no specialist review ran, and the implementation was written directly inside this lane's own write set.
    - The code-coverage sub-gate errored on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported for the two owned files and it is unavailable, not owed.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this dispatch window, so the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 5 are five session tool-execution outcomes inside the dispatch window, not validation failures - the slice's own validation block reports 4 of 4 passed and failed 0.
    - The live MCP server was not killed and not reset - the pre_execute_hook returned an empty RAG context, so the plan-mandated fresh-process fallback was used for the reconnaissance and the route used is recorded here.
  duration_ms: 299029
  context_tokens: null
  tool_executions: 304
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-mcp closure record with the four-category lean telemetry review
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-mcp six-field block, the twelfth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-mcp - MEASURED, duration_ms 299029, tool_executions 304, validation 4 of 4 passed
    - scripts/agent-customization/mcp-env.mjs - the one shared sanitized-environment builder, with the module-private TURSO_ENV_PREFIX and the exported buildSanitizedEnv
    - scripts/agent-customization/mcp/neataptic-gate-mcp.mjs - the import at :49, the identity re-export at :56 and the gate's own child spawn at :272 - the gate-local copy is gone
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed at 0.405 s - the red contract, green with zero edits to the red home
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs - 29 of 29 passed at 1.12 s - the pre-existing gate suite, still green
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/lazy-facade-core.test.mjs - 71 of 71 passed at 0.363 s
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - 20 of 20 passed at 0.579 s
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync, 0 errors and 0 warnings
    - npm run quality:folder -- --folder=scripts/agent-customization - PASS, 0 ESLint errors across 33 files and 6 of 6 exported symbols documented
    - gate id slice-advancement - pass true over the slice's own two-file write set, severity FULL, 7 gates, failedGates empty
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 304 total, 299 completed, 5 failed, 5 sessions observed, bucket mix edit 43 / exec 121 / other 26 / read 74 / search 40
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the twelfth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-mcp.json
```

### TR-S4-env-red — The shared sanitized-environment contract is authored RED-FIRST in its own new test file

```yaml
slice_summary:
  slice_id: TR-S4-env-red
  outcome: pass
  decisions:
    - The red contract was authored before any production byte existed and was never edited by the implementing slice - scripts/agent-customization/mcp-env.test.mjs is TR-S4-env-red's own write, its LastWriteTime of 06:20:10 predates both writes of TR-S4-env-mcp (mcp-env.mjs at 06:25:43 and the gate at 06:25:56), and the read-only git status still shows it as an untracked file.
    - The red was non-vacuous - RED-1 through RED-4 each failed by assertion against the pre-implementation baseline, with zero uncaught ERR_MODULE_NOT_FOUND, so the module-resolution failure was converted into a named assertion failure instead of a crash that would pass the suite by accident.
    - Two measured probes prove the red had teeth - the raw environment leak probe carried the four ambient names TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and the pre-existing gate-local builder already satisfied the RED-4 expectation - so the contract was red for a real reason and not because of a typo.
    - The RAG route used was the plan-mandated fresh-process direct-read fallback - get_slice_context for TR-S4-env-red returned an empty context (chunks empty, token_count 0, dense_state null) on both the workflow and the gate server, so the slice ran on the plan packet and the direct file reads, and the route used is recorded here.
    - Every counting measurement in this closure cleared the four ambient TURSO_* variables in the same invocation - the ambient shell carries TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and native libsql fails under that contamination with Windows OS error 123.
    - The independent green was measured by this closure lane and not inherited - the focused red-home suite and the three sibling suites were run in this closure, and the red home was not edited to achieve it.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window, so the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 4 are four session tool-execution outcomes inside the dispatch window, not validation failures - the slice's own validation block reports 3 of 3 passed and failed 0.
    - The third validation result carries a null duration - the plan-sync command's PASS verdict is measured, but its per-command wall-clock was not captured into the payload, and the writer's validator accepted the null rather than a fabricated number.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no specialist review ran.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - The sanitized-environment coverage is not complete - the two remaining spawn surfaces (the MCP facade child in mcp/lazy-facade-core.mjs and the shell-free helper child in mcp/mcp-utils.mjs) are untouched and belong to TR-S4-env-facade and TR-S4-env-helper, so the ambient-family risk stays open and owned.
    - Only this closure moved a status token - TR-S4-env-red flipped WIP to DONE here and TR-S4-env-facade flipped PLANNED to WIP here as the next frontier; STEP 04, PHASE 2 and the plan stay WIP because TR-S4-env-facade, TR-S4-env-helper and TR-S4-env-green are still open, and the competing lane was neither re-opened nor demoted.
  duration_ms: 150263
  context_tokens: null
  tool_executions: 136
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-red closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-env-facade as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-red six-field block, the thirteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-red - MEASURED, duration_ms 150263, tool_executions 136, validation 3 of 3 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed at 0.399 s - the independent green on the unedited red home
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/lazy-facade-core.test.mjs scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - 120 of 120 passed at 1.676 s
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync, 0 errors and 0 warnings
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 136 total, 132 completed, 4 failed, 5 sessions observed, bucket mix read 38 / exec 35 / search 26 / edit 21 / other 16
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the thirteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-red.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-facade — The MCP facade server child inherits the sanitized environment

```yaml
slice_summary:
  slice_id: TR-S4-env-facade
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the facade suite, the three sibling suites and the plan-sync validator were all run in this closure.
    - Every counting measurement in this closure cleared the four ambient TURSO_* variables in the same invocation - the ambient shell carries TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and native libsql fails under that contamination with Windows OS error 123.
    - The implementation write set is exactly two files and matches AC-04B - scripts/agent-customization/mcp/lazy-facade-core.mjs at +6/-1 and scripts/agent-customization/mcp/lazy-facade-core.test.mjs at +114/-0, 119 insertions and 1 deletion in total, and the shared builder was not duplicated because the facade imports buildSanitizedEnv from mcp-env.mjs.
    - The red home was not edited by this slice - scripts/agent-customization/mcp-env.test.mjs belongs exclusively to TR-S4-env-red, so this slice only added its own cases to the facade suite.
    - The RAG route used was the plan-mandated fresh-process direct-read fallback - get_slice_context for TR-S4-env-facade returned an empty context (chunks empty, token_count 0, dense_state null) on both the workflow and the gate server, so the slice ran on the plan packet and the direct file reads, and the route used is recorded here.
    - The ledger was written through the sanctioned writer - scripts/telemetry/write-slice-ledger.mjs main() was invoked from a piped ESM module because the --validation JSON flag cannot survive PowerShell native-argument binding, and the payload was built in JavaScript and passed through an environment variable.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window, so the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 1 is one session tool-execution outcome inside the dispatch window, not a validation failure - the slice's own validation block reports 3 of 3 passed and failed 0.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no specialist review ran.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - The sanitized-environment coverage is not complete - the shell-free helper child in mcp/mcp-utils.mjs still passes no env key at all and belongs to TR-S4-env-helper, which is opened as the next frontier, so the ambient-family risk stays open and owned.
    - Only this closure moved a status token - TR-S4-env-facade flipped WIP to DONE here and TR-S4-env-helper flipped PLANNED to WIP here as the next frontier; STEP 04, PHASE 2 and the plan stay WIP because TR-S4-env-helper and TR-S4-env-green are still open, and the competing lane was neither re-opened nor demoted.
  duration_ms: 99691
  context_tokens: null
  tool_executions: 132
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-facade closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-env-helper as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-facade six-field block, the fourteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-facade - MEASURED, duration_ms 99691, tool_executions 132, validation 3 of 3 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/lazy-facade-core.test.mjs - 76 of 76 passed at 0.364 s - the independent green on the facade suite
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - 53 of 53 passed at 1.76 s - the sibling suites
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync, 0 errors and 0 warnings
    - git diff over scripts/agent-customization/mcp/lazy-facade-core.mjs and scripts/agent-customization/mcp/lazy-facade-core.test.mjs - the two-file write set matching AC-04B
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 132 total, 131 completed, 1 failed, 5 sessions observed, bucket mix read 42 / exec 34 / search 24 / edit 8 / other 24
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the fourteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-facade.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-helper — The shell-free command child inherits the sanitized environment

```yaml
slice_summary:
  slice_id: TR-S4-env-helper
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the helper suite, the three sibling suites and the plan-sync validator were all run in this closure.
    - Every counting measurement in this closure cleared the four ambient TURSO_* variables in the same invocation - the ambient shell carries TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and native libsql fails under that contamination with Windows OS error 123.
    - The implementation write set is exactly two files and matches AC-04C - scripts/agent-customization/mcp/mcp-utils.mjs at +8/-0 and scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs at +88/-0, 96 insertions and 0 deletions in total, and the shared builder was not duplicated because the helper imports buildSanitizedEnv from mcp-env.mjs.
    - The shell false shape and the command shape are unchanged - the only production edit besides the one import is the env key added to the spawn options, and the red home was not edited to achieve the green.
    - The red home was not edited by this lane - scripts/agent-customization/mcp-env.test.mjs belongs exclusively to TR-S4-env-red, so its LastWriteTime of 12/1/2026 11:20:10 UTC and its SHA-256 1DC8E86CEC5258B1908A3ACEF3B2A688DB8661E3030B98922A3A1FD3B4616860 are unchanged across this closure.
    - The RAG route used was the plan-mandated fresh-process fallback - get_slice_context for TR-S4-env-helper returned an empty context (chunks empty, token_count 0, dense_state null) on both the workflow and the gate server, so the slice ran on the plan packet and the direct file reads, and the route used is recorded here.
    - The fresh-process RAG route measured non-empty this time - 20 chunks retrieved and 4 chunks in context for the plan-scoped shape at token_count 2452 with dense_state warm and rerank_state warm, and 10 chunks in context for each of the slice_id-only, plan_path-only and file_path-only shapes - so the query-side zero-chunk reading the TR-S4-env-facade closure measured is not reproduced and the retrieved chunks resolve to the plan and its companion log.
    - The ledger was written through the sanctioned writer - scripts/telemetry/write-slice-ledger.mjs main() was invoked from a piped ESM module because the --validation JSON flag cannot survive PowerShell native-argument binding, and the payload was built in JavaScript and passed through an environment variable.
    - The delivered context-token count is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered = null); it is reported as null, never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this dispatch window (logs/telemetry/log.jsonl, metric.jsonl and trace.jsonl are all 0 bytes), so the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 9 are nine session tool-execution outcomes inside the dispatch window, not validation failures - the slice's own validation block reports 3 of 3 passed and failed 0.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no specialist review ran.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - The sanitized-environment coverage is not complete - the five reindex-hook spawn sites in the two hooks are untouched and belong to TR-S4-env-hook-reindex and TR-S4-env-hook-freshness, so the ambient-family risk on those sites stays open and owned.
    - Only this closure moved a status token - TR-S4-env-helper flipped WIP to DONE here and TR-S4-env-green flipped PLANNED to WIP here as the next frontier; STEP 04, PHASE 2 and the plan stay WIP because TR-S4-env-green is still open, and the competing lane was neither re-opened nor demoted.
  duration_ms: 54317
  context_tokens: null
  tool_executions: 157
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-helper closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-env-green as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-helper six-field block, the fifteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-helper - MEASURED, duration_ms 54317, tool_executions 157, validation 3 of 3 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - 22 of 22 passed at 0.602 s with WALL-CLOCK 3206 ms - the independent green, including the two new AC-04C cases
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/lazy-facade-core.test.mjs - 109 of 109 passed at 1.797 s with WALL-CLOCK 3978 ms - the sibling suites, with the red home green and unedited
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync, 0 errors and 0 warnings with WALL-CLOCK 93 ms
    - git diff --numstat over scripts/agent-customization/mcp/mcp-utils.mjs and scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - the two-file write set matching AC-04C
    - scripts/agent-customization/mcp/mcp-utils.mjs - the import of buildSanitizedEnv from mcp-env.mjs and the env key added to the spawn options
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 157 total, 148 completed, 9 failed, 6 sessions observed, bucket mix search 46 / exec 44 / read 41 / other 21 / edit 5
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the fifteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-helper.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-green — The R8 MCP process tree is verified, not merely applied

```yaml
slice_summary:
  slice_id: TR-S4-env-green
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the five declared Step-04 validation commands were each run exactly once and all five exited 0, with 131 tests passing and 0 failing and 0 skipped across the four focused suites and the plan-sync validator.
    - Every counting measurement in this closure cleared the four ambient TURSO_* variables in the same invocation - the ambient shell carries TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and native libsql fails under that contamination with Windows OS error 123.
    - The red home was re-read and proven unchanged - scripts/agent-customization/mcp-env.test.mjs still measures 7885 bytes and 217 lines with SHA-256 1DC8E86CEC5258B1908A3ACEF3B2A688DB8661E3030B98922A3A1FD3B4616860 and mtime 2026-12-01 11:20:10 UTC, identical to the TR-S4-env-red baseline, so no implementing slice edited the contract.
    - The gate re-export identity was re-read and proven - a fresh node process importing both scripts/agent-customization/mcp/neataptic-gate-mcp.mjs and scripts/agent-customization/mcp-env.mjs measured same_function_object true with gate_type function, zero leaked TURSO_* keys, KEEP_ME kept and the undefined-valued entry skipped.
    - All three named spawn surfaces were re-read and proven - the gate child at neataptic-gate-mcp.mjs 272 receives env buildSanitizedEnv, the facade child at lazy-facade-core.mjs 567 receives env buildSanitizedEnv spread over process.env with cwd repoRoot unchanged, and the shell-free helper child at mcp-utils.mjs 357 receives env buildSanitizedEnv next to shell false with the command shape unchanged.
    - The delivered context_tokens counter is unavailable with the reason delivered_token_count_unavailable - the dispatch record carried context_tokens_delivered as null, so it is reported as null and never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window because the three telemetry jsonl files are 0 bytes, so the slice's own measurement is repo-owned and available.
    - The FAIL undefined line in the gate suite output is a stdout artefact and not a jest failure - customization-utils.mjs line 127 prints the report name and the gate's own child report carried no name.
    - The ledger's own usage.tool_executions.failed_executions of 3 are three session tool-execution outcomes inside the dispatch window and not validation failures - this slice's own validation block reports 5 of 5 passed and failed 0.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no specialist review ran.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - The ambient family is not closed in general - this roll-up proves the three named R8 spawn surfaces only, and the remaining surfaces belong to Step 05's TR-S4-surface slice, so the broader posture stays open and owned.
    - Only this closure moved a status token - TR-S4-env-green flipped WIP to DONE here, TR-S4-env-hook-reindex flipped PLANNED to WIP here as the next frontier, STEP 04 flipped WIP to DONE and STEP 05 flipped PLANNED to WIP, so PHASE 2 stays WIP and exactly one WIP step remains.
    - The RAG route used was the plan-mandated fresh-process direct-read fallback - get_slice_context for TR-S4-env-green returned an empty context with chunks empty and token_count 0 and dense_state null on both the workflow and the gate server, so the slice ran on the plan packet and the direct file reads, and the route used is recorded here.
  duration_ms: 232028
  context_tokens: null
  tool_executions: 325
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-green closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-env-hook-reindex as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-green six-field block, the sixteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-green - MEASURED, duration_ms 232028, tool_executions 325, validation 5 of 5 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed at 0.43 s, 2900 ms wall
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs - 29 of 29 passed at 1.119 s, 3574 ms wall
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/lazy-facade-core.test.mjs - 76 of 76 passed at 0.311 s, 2491 ms wall
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs - 22 of 22 passed at 0.589 s, 2876 ms wall
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, 143 ms wall
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 325 total, 322 completed, 3 failed, 6 sessions observed, bucket mix exec 124 / read 68 / search 64 / other 37 / edit 32
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the sixteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-green.json
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-hook-reindex — The post-write reindex hook spawns its child with the sanitized environment

```yaml
slice_summary:
  slice_id: TR-S4-env-hook-reindex
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the four declared Step-05 validation commands were all run in this closure and all four exited 0, with 57 tests passing and 0 failing and 0 skipped across the three focused suites plus the plan-sync validator.
    - The three focused suites were run twice in this closure - the first run established the exit codes and the second run captured the counts - and both runs agreed.
    - Every counting measurement in this closure cleared the four ambient TURSO_* variables in the same invocation - the ambient shell carries TURSO_AUTH_TOKEN, TURSO_DATABASE_URL, TURSO_SYNC_INTERVAL and TURSO_SYNC_URL, and native libsql fails under that contamination with Windows OS error 123.
    - The AC-05A contract was re-read at the source and proven - scripts/agent-customization/hooks/post-write-reindex-hook.mjs carries the named import of buildSanitizedEnv from '../mcp-env.mjs' at line 34, the spawn at line 142 and the sanitized environment handed to that spawn at line 149, and the module defines no second copy of the builder and no local TURSO_ENV_PREFIX.
    - The hook's own test was re-read and proven - the suite drives the hook's own spawn path, hands the very spawn options to a real child process (a spawnSync of process.execPath) that reports the environment it observed, and asserts that no TURSO_* key survives whatever its case while a non-TURSO probe key is kept - so the proof is the child's environment and not the helper in isolation.
    - The delivered context_tokens counter is unavailable with the reason delivered_token_count_unavailable - the dispatch record carried context_tokens_delivered as null, so it is reported as null and never as 0.
    - otel_state is NO-DATA while measurement_state is MEASURED - the layer-A OpenTelemetry leg carries no record for this window because the three telemetry jsonl files are 0 bytes, so the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 0 are zero failed tool-execution outcomes inside this slice's dispatch window and not validation failures - this slice's own validation block reports 4 of 4 passed and failed 0.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed; the consolidated slice-advancement gate still returned pass true with six of its seven sub-gates green and the code-coverage sub-gate skipped as a tooling failure.
    - The FAIL undefined line in the gate suite output is a stdout artefact and not a jest failure - customization-utils.mjs line 127 prints the report name and the gate's own child report carried no name.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no fresh specialist review ran.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - The ambient family is not closed in general - this slice proves the post-write reindex hook's own spawn site only, and the pre-dispatch freshness hook's four sites belong to TR-S4-env-hook-freshness, so the broader posture stays open and owned.
    - Only this closure moved a status token - TR-S4-env-hook-reindex flipped WIP to DONE here, TR-S4-env-hook-freshness flipped PLANNED to WIP here as the next frontier, and STEP 05 and PHASE 2 stay WIP, so exactly one WIP step and exactly one WIP slice remain.
    - The RAG route used was the plan-mandated fresh-process direct-read fallback - get_slice_context for TR-S4-env-hook-reindex returned an empty context with chunks empty and token_count 0 and dense_state null, so the slice ran on the plan packet and the direct file reads, and the route used is recorded here.
    - The stale dispatch record of the next slice is carried forward as a risk - logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-hook-freshness.json carries dispatch_seq 15612 and a monotonic base of 0xdd9c5996f61c written at 5:59, so unless the dispatch-time producer rewrites it, the next slice's duration_ms would be inflated.
  duration_ms: 94075
  context_tokens: null
  tool_executions: 110
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-hook-reindex closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-env-hook-freshness as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-hook-reindex six-field block, the seventeenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-hook-reindex - MEASURED, duration_ms 94075, tool_executions 110, validation 4 of 4 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - 19 of 19 passed at 0.434 s, 2646 ms wall
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - 34 of 34 passed at 1.532 s, 3699 ms wall
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed at 0.447 s, 2532 ms wall
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, 96 ms wall
    - scripts/agent-customization/hooks/post-write-reindex-hook.mjs - the slice's production file, re-read against AC-05A
    - scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - the slice's test file - the spawned child environment describe block that asserts the environment observed by a REAL spawned reporter child
    - scripts/agent-customization/mcp-env.mjs - the one shared sanitized-environment builder owned by TR-S4-env-mcp, which the hook imports rather than copies
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the seventeenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-hook-reindex.json
    - logs/slice-ledger/tool-executions.jsonl - the dispatch-window counter - 110 total, 110 completed, 0 failed, 5 sessions observed, bucket mix exec 37 / read 29 / other 22 / search 15 / edit 7
    - logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-env-hook-freshness — The pre-dispatch freshness hook hands every child the sanitized environment

```yaml
slice_summary:
  slice_id: TR-S4-env-hook-freshness
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the four declared Step-05 validation commands were run twice in this closure and both runs agreed, so 70 tests passed with 0 failed and 0 skipped, plus the plan-sync validator, with all four ambient TURSO_* variables cleared in the same invocation.
    - The dispatch record was confirmed current before any duration was measured - the dispatch-time producer had rewritten logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-hook-freshness.json to dispatch_seq 17434 and started_monotonic_ns 0xe93b33210590, which implies the wall clock 2026-12-01T14:32:30.013Z against the record file's own mtime of 2026-12-01T14:32:30.015Z - a 2 ms agreement - and seq 17434 matches the observation log's own seq 17434 for this slice.
    - The known stale record was never used - the stale pair dispatch_seq 15612 and started_monotonic_ns 0xdd9c5996f61c written at 05:59 is not on disk, it was overwritten by the producer, and no duration in this closure is derived from it; had it been used the duration_ms would have been inflated by about 3.5 hours.
    - The measured duration_ms 134514 is the closure lane's dispatch window - from the current base at 2026-12-01T14:32:30.013Z to the sanctioned writer's run - and the slice's implementation work ran under the earlier dispatch base 0xe8d8be72b278, which implies 2026-12-01T14:25:27.149Z, so the interval between the two dispatch bases is 422864 ms; that interval is reported as a dispatch-base distance and not as a slice duration.
    - The RAG route used was the plan-mandated fresh-process fallback - the live get_slice_context on both the workflow and the gate MCP servers returned the plan packet with an empty corpus context (chunks empty, token_count 0, dense_state null), the documented live-server defect, so a newly spawned node process (pid 607424) called searchContext in scripts/mcp-semantic/tools/search-context.mjs with the same query and the same metadata filter and returned 9 results, chunkCount 20, token_count 2472 and dense_state warm - the route used is recorded here.
    - The fresh-process retrieval-window size of 2472 tokens is not a delivered-token count - the delivered context_tokens counter stays null with the reason delivered_token_count_unavailable and is never reported as 0.
    - The AC-05B contract was re-read at the source and proven - scripts/agent-customization/hooks/pre-dispatch-freshness-hook.mjs imports buildSanitizedEnv from '../mcp-env.mjs' at line 53 and hands the sanitized environment to all four spawn sites at lines 186, 204, 250 and 264, and the module defines no second copy of the builder and no local TURSO_ENV_PREFIX.
    - AC-05B's quoted line numbers 156, 173, 210 and 219 are stale by the hook's own growth of 45 added and 2 removed lines - the four spawn sites are what the criterion names, and all four are proven, so the criterion is met and the anchor numbers are carried forward as a stale quotation rather than as a failure.
    - The hook's own test proves all four sites - the SPAWN_SITES array carries exactly 4 entries with 3 assertions each (the explicit env with no TURSO_* key, the environment a real spawned child observed, and env identity with the shared builder's output) plus one test asserting the hook imports the shared module and defines no second copy.
    - The ledger's usage.tool_executions.failed_executions of 8 are 8 failed tool-execution outcomes in the slice's observation log - every one of them in the 'search' bucket, the live MCP RAG route's empty-result searches - and they are not validation failures, because this slice's own validation block reports 4 of 4 passed and 0 failed.
    - The tool_executions counter is slice-id-scoped lifetime and not dispatch-window-scoped - the writer filters the observation log by slice_id alone, so the 208 executions span 5 sessions and include the pre-dispatch era, while the subset at or after the current dispatch_seq 17434 was 20 observations; the counter is reported as the writer produced it and is not windowed.
    - otel_state is NO-DATA while measurement_state is MEASURED - the three telemetry jsonl files are 0 bytes, so the layer-A OpenTelemetry leg carries no record for this window and the slice's own measurement is repo-owned and available.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect owned by 00-helping, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - The FAIL undefined line in the gate suite output is a stdout artefact of the gate child at customization-utils.mjs line 127 and is not a jest failure.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it, and no agent was dispatched at all because the user forbade delegation for this closure.
    - The stale dispatch record of the next slice is carried forward as a risk - logs/slice-ledger/dispatch/telemetry-repair__TR-S4-surface.json still carries dispatch_seq 15611 and started_monotonic_ns 0xdd9a5b1d3d68 written at 2026-12-01T10:59:24.567Z, so unless the dispatch-time producer rewrites it, the next slice's duration_ms would be inflated.
    - Only this closure moved a status token - TR-S4-env-hook-freshness flipped WIP to DONE here, TR-S4-surface flipped PLANNED to WIP here as the next frontier, and STEP 05 and PHASE 2 stay WIP, so exactly one WIP step and exactly one WIP slice remain.
    - The ambient family is not closed in general - this slice proves the pre-dispatch freshness hook's own four spawn sites only, and the shared builder's other surfaces were proven by the earlier slices, so the broader posture stays open and owned.
  duration_ms: 134514
  context_tokens: null
  tool_executions: 208
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-env-hook-freshness closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-surface as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-env-hook-freshness six-field block, the eighteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-env-hook-freshness - MEASURED, duration_ms 134514, tool_executions 208, validation 4 of 4 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - 47 of 47 passed, 4340 ms wall, exit 0
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed, 2676 ms wall, exit 0
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - 19 of 19 passed, 2462 ms wall, exit 0
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, 109 ms wall
    - scripts/agent-customization/hooks/pre-dispatch-freshness-hook.mjs - the slice's production file - the shared-builder import at line 53 and the four sanitized-environment spawn sites at lines 186, 204, 250 and 264
    - scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - the slice's test file - the SPAWN_SITES array with 4 entries and the spawned child environment describe block
    - scripts/agent-customization/mcp-env.mjs - the one shared sanitized-environment builder owned by TR-S4-env-mcp, which the hook imports rather than copies
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the eighteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-hook-freshness.json
    - logs/slice-ledger/tool-executions.jsonl - the slice's observation counter - 208 total, 200 completed, 8 failed, 5 sessions observed, bucket mix exec 64 / read 56 / search 47 / other 23 / edit 18
    - logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-surface — The plan index and the roadmap describe the live lane

```yaml
slice_summary:
  slice_id: TR-S4-surface
  outcome: pass
  decisions:
    - The independent green was measured by this closure lane and not inherited - the four declared Step-05 validation commands were all run in this closure and all four exited 0, with 70 tests passed, 0 failed and 0 skipped, and the plan-sync validator was run twice, once before the three tracker edits and once after them, so it covers the final plan bytes.
    - The dispatch record was confirmed current before any duration was measured - the dispatch-time producer had rewritten logs/slice-ledger/dispatch/telemetry-repair__TR-S4-surface.json, and the record in place at measurement time carried dispatch_seq 17642 and started_monotonic_ns 0xea31b024a21c, which implies the wall clock 2026-12-01T14:50:08.672Z against the record file's own mtime of 2026-12-01T14:50:08.674Z - a 2 ms agreement - and seq 17642 correlates exactly with the observation log's own seq 17642 for this slice.
    - The known stale pair was never used - dispatch_seq 15611 and started_monotonic_ns 0xdd9a5b1d3d68 written at 2026-12-01T10:59:24.567Z is not on disk, the producer had overwritten it, and no duration in this closure is derived from it; had it been used the duration_ms would have been inflated by hours.
    - The measured duration_ms 140320 is the closure lane's dispatch window - from the current base to the sanctioned writer's run - and the writer computed it from that same current record.
    - The RAG route used was the plan-mandated fresh-process fallback - the live get_slice_context on both the workflow and the gate MCP server returned the plan packet with an empty corpus context (chunks empty, token_count 0, dense_state null), the documented live-server defect, so a newly spawned node process (pid 612460) called searchContext in scripts/mcp-semantic/tools/search-context.mjs with the same query the workflow MCP builds for this slice and the same metadata filter - the plan-scope LIKE predicate OR-ed with the two files_to_change predicates - and returned 2 chunks in context over 20 retrieved with token_count 2338, dense_state warm and rerank_state warm on the primary query, and 4 chunks over 20 with token_count 2472 and dense_state warm on the acceptance-criteria query.
    - The fresh-process retrieval-window size is not a delivered-token count - the delivered context_tokens counter is unavailable with the reason delivered_token_count_unavailable (the dispatch record carried context_tokens_delivered as null), so it is reported as null and never as 0.
    - The AC-05C contract was re-read against the live bytes and both registration surfaces named the live shape - plans/README.md:7 and plans/Roadmap.md:26 both carry 2 phases, 5 steps, 23 slices and 60 h, Phase 1 DONE with Step 01 and Step 02 DONE, Phase 2 WIP with Step 03 PLANNED and BLOCKED PENDING THE USER COMMIT, Step 04 DONE with all FIVE of its slices DONE and Step 05 WIP - so the implementation half of this slice was already applied by the 04-implementing lane and this closure verified it against the live bytes rather than re-writing it.
    - The verification found the active-slice pointer stale again, because this closure's own status flips made it stale, so this closure advanced it inside the slice's own write set - the two surfaces are exactly TR-S4-surface's own files, and AC-05C requires the entries to name the live active-slice family, so closing the slice with a stale pointer would have closed it with its own criterion false - the family clause now reads TR-S4-env-hook-reindex DONE, TR-S4-env-hook-freshness DONE, TR-S4-surface DONE, TR-S4-neatracing-headings WIP as THE ACTIVE SLICE and TR-S4-activation-green PLANNED, and the NEXT-BOUNDARY clause now reads STEP 05's FIRST THREE SLICES ARE DONE and names TR-S4-neatracing-headings as the active slice; no other byte of either surface was touched and the three tool calls trigger phrases were left untouched.
    - The two tool calls occurrences are left untouched and were re-read as such - plans/README.md:5 and plans/README.md:18 each carry exactly one occurrence, both are trigger phrases inside the OpenTelemetry lane's entries, and plans/README.md:7 and plans/Roadmap.md:26 name the counter tool_executions in their R7 clauses.
    - AC-05C's own quoted live-status text was stale and was corrected in this closure - it named the old shape (Step 04 WIP with TR-S4-env-red WIP, and Step 05 PLANNED) and now names Step 04 DONE with all FIVE of its slices DONE and Step 05 WIP, which is the live state; the criterion's own requirement clauses - the stale Phase 1 WIP and Step 01 WIP tokens, the stale TR-S1-green pointer in both the Step-01 clause and the NEXT BOUNDARY clause and the 2026-11-29 B1-R verification verdict in that NEXT BOUNDARY clause all replaced, and the R6 clause stating that the compaction is BLOCKED pending the user commit - were verified against the live bytes and hold.
    - otel_state is NO-DATA while measurement_state is MEASURED - the three telemetry jsonl files are 0 bytes, so the layer-A OpenTelemetry leg carries no record for this window and the slice's own measurement is repo-owned and available.
    - The ledger's own usage.tool_executions.failed_executions of 1 is one failed tool-execution outcome inside the slice's observation log (seq 17615, session 2eb606a55691, bucket other) and not a validation failure - this slice's own validation block reports 4 of 4 passed and 0 failed.
    - The tool_executions counter is slice-id-scoped lifetime and not dispatch-window-scoped - the writer filters the observation log by slice_id alone, so the 175 span 5 sessions and include the pre-dispatch era; the counter is reported as the writer produced it and is not windowed.
    - The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.
    - The four-category lean telemetry review was read-only over the fixed read-set - no new collector, ledger, tool or subagent was created for it.
    - No agent was dispatched - the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no fresh specialist review ran.
    - Only this closure moved a status token - TR-S4-surface flipped WIP to DONE here, TR-S4-neatracing-headings flipped PLANNED to WIP here as the next frontier, and STEP 05 and PHASE 2 stay WIP, so exactly one WIP step and exactly one WIP slice remain.
    - The stale dispatch record of the next slice is carried forward as a risk - logs/slice-ledger/dispatch/telemetry-repair__TR-S4-neatracing-headings.json still carries dispatch_seq 15614 and started_monotonic_ns 0xdd9e63284fbc written at 2026-12-01T10:59:41Z, so unless the dispatch-time producer rewrites it, the next slice's duration_ms would be inflated.
  duration_ms: 140320
  context_tokens: null
  tool_executions: 175
  evidence:
    - plans/telemetry-repair.plans.md - the '## Latest validation evidence' TR-S4-surface closure record with the four-category lean telemetry review, and the refreshed '## Handoff query' naming TR-S4-neatracing-headings as the next frontier
    - plans/telemetry-repair.logs.md - the '## Slice summaries' TR-S4-surface six-field block, the nineteenth block in this section
    - plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S4-surface - MEASURED, duration_ms 140320, tool_executions 175, validation 4 of 4 passed
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - 19 of 19 passed at 0.57 s, 3802 ms wall, exit 0
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - 47 of 47 passed at 1.943 s, 4844 ms wall, exit 0
    - npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed at 0.425 s, 2607 ms wall, exit 0
    - node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, 105 ms wall after the three tracker edits, exit 0
    - plans/README.md - the slice's first registration surface - the Telemetry Repair entry at line 7, re-read against AC-05C
    - plans/Roadmap.md - the slice's second registration surface - the Telemetry Repair entry at line 26, re-read against AC-05C
    - scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the nineteenth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-surface.json
    - logs/slice-ledger/tool-executions.jsonl - the slice's observation counter - 175 total, 174 completed, 1 failed, 5 sessions observed, bucket mix exec 58 / read 49 / search 34 / other 25 / edit 9
    - logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA
    - logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review
    - scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set
```

### TR-S4-neatracing-headings — The paused NeatRacing tracker no longer advertises an active phase or an active step

```yaml
slice_summary:
  slice_id: TR-S4-neatracing-headings
  outcome: pass
  decisions:
    - 'The independent green was measured by this closure lane and not inherited: the four declared Step-05 validation commands all ran in this closure and all four exited 0 - 19 of 19, 47 of 47 and 4 of 4 across the three focused suites plus the plan-sync validator at 0 errors and 0 warnings - 70 tests passed, 0 failed, 0 skipped - with all four ambient TURSO_* variables cleared in the same invocation.'
    - 'The dispatch record was confirmed current immediately before the sanctioned writer ran: the record in place at that moment carried dispatch_seq 17862 and started_monotonic_ns 0xeb6f1f6548dc, which implies the wall clock 2026-12-01T15:12:52.044Z against the mtime of the record file itself, 2026-12-01T15:12:52.045Z - a 1.04 ms agreement - and seq 17862 correlates exactly with the seq 17862 row of the observation log for this slice, inside the seq range 15614 to 17899 of that log.'
    - 'The known stale pair was never used: dispatch_seq 15614 and started_monotonic_ns 0xdd9e63284fbc written at 2026-12-01T10:59:41Z is not on disk, the dispatch-time producer had rewritten the record twice during the session, so no duration in this closure is derived from it - had it been used the duration_ms would have been inflated by hours.'
    - 'The measured duration_ms 588395 is the dispatch window of the closure lane - from the current base to the run of the sanctioned writer - and the writer computed it from that same current record.'
    - 'The RAG route used was the plan-mandated fresh-process fallback: the live get_slice_context on both the workflow and the gate MCP server returned the plan packet with an empty corpus context (chunks empty, token_count 0, dense_state null), the documented live-server defect, so a newly spawned node process called searchContext in scripts/mcp-semantic/tools/search-context.mjs with the same query the workflow MCP builds for this slice and the same metadata filter - the plan-scope LIKE predicate OR-ed with the two files_to_change predicates.'
    - 'That fresh-process run returned 10 results and 10 assembled chunks with token_count 2486, dense_state warm and rerank_state warm on the primary query, whose context reached both plans/neatracing-voxel-racer.plans.md and plans/telemetry-repair.plans.md, and 8 results and 8 assembled chunks with token_count 2498, dense_state warm and rerank_state warm on the acceptance-criteria query, whose context reached plans/neatracing-voxel-racer.plans.md - the two windows sum to the delivered context_token_count 4984 with token_count_measured true, and the whole measurement was reproduced exactly by a second fresh-process run in this closure.'
    - 'The delivered context_tokens counter is available in this closure: the dispatch record carried context_tokens_delivered as the number 4984, so usage.token_usage.available is true with unavailable_reason null, while the prompt, completion and total token sub-counters stay null and are never reported as 0.'
    - 'The AC-05D contract was re-read against the live bytes: plans/neatracing-voxel-racer.plans.md carries the bare PLANNED token on the Phase 5 heading and on the Step 30 heading, so the PHASE_PATTERN and the STEP_PATTERN in mcp-plan-utils.mjs read the paused lane as paused and the workflow MCP reports no active phase and no active step for a lane paused behind this plan - the implementation half was already applied by the 04-implementing lane and this closure verified it against the live bytes rather than re-writing it.'
    - 'The paused lane was preserved: every other byte of plans/neatracing-voxel-racer.plans.md is preserved, the top-level status stays PLANNED, and the companion log plans/neatracing-voxel-racer.logs.md was not touched by this slice - its uncommitted inserted region is still 315 lines and the compaction lane stays blocked pending the user commit.'
    - 'The registration-surface pointer was not advanced by this closure and the obligation is carried forward: plans/README.md:7 and plans/Roadmap.md:26 are the own write set of TR-S4-surface and that slice is DONE, the live handoff caution says do not edit them from any other slice, the Step-05 stop condition forbids a slice writing a file another slice owns, and the closure of TR-S4-surface ruled that a pointer advance by a slice whose write set excludes the surfaces is an unresolved ownership question carried forward, not acted on - so this closure re-read both surfaces and measured the pointer as still naming TR-S4-neatracing-headings as the active slice, and the wave-end advance is owned by the AC-05E of TR-S4-activation-green, which requires the index entry and the roadmap entry to name the live shape and the live boundary after the last slice closes.'
    - 'The pointer is transiently stale after this closure and that risk is disclosed, not silent: both registration surfaces still name TR-S4-neatracing-headings as the active slice after the flip to DONE in this closure, so a reader who navigates by the registration surfaces alone would be pointed at a closed slice - the tracker and its handoff query are the authoritative boundary and both name TR-S4-activation-green.'
    - 'otel_state is NO-DATA while measurement_state is MEASURED: the three telemetry jsonl files are 0 bytes, so the layer-A OpenTelemetry leg carries no record for this window, and the measurement of the slice is repo-owned and available.'
    - 'The failed_executions of 5 in usage.tool_executions are five failed tool-execution outcomes inside the observation log of the slice and not validation failures - the validation block of this slice reports 4 of 4 passed and 0 failed.'
    - 'The tool_executions counter is slice-ID-scoped lifetime and not dispatch-window-scoped: the writer filters the observation log by slice_id alone, so the 402 span 6 sessions and include the pre-dispatch era, and the counter is reported as the writer produced it and is not windowed.'
    - 'The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.'
    - 'The four-category lean telemetry review was read-only over the fixed read-set: no new collector, ledger, tool or subagent was created for it.'
    - 'No agent was dispatched: the user forbade delegation for this closure, so no build_dispatch_packet, no subagent and no fresh specialist review ran.'
    - 'Only this closure moved a status token: TR-S4-neatracing-headings flipped WIP to DONE, TR-S4-activation-green flipped PLANNED to WIP as the next frontier, and STEP 05 and PHASE 2 stay WIP, so exactly one WIP step and exactly one WIP slice remain.'
    - 'The compaction lane TR-S3-compact stays PLANNED and blocked pending the user commit, so closing this slice does not close Phase 2.'
    - 'The stale dispatch record of the next slice is carried forward as a risk: logs/slice-ledger/dispatch/telemetry-repair__TR-S4-activation-green.json still carries the pre-session pair and must have its currency confirmed before the ledger of that slice is written.'
  duration_ms: 588395
  context_tokens: 4984
  tool_executions: 402
  evidence:
    - 'plans/telemetry-repair.plans.md - the `## Latest validation evidence` TR-S4-neatracing-headings closure record with the four-category lean telemetry review, and the refreshed `## Handoff query` naming TR-S4-activation-green as the next frontier'
    - 'plans/telemetry-repair.logs.md - the `## Slice summaries` TR-S4-neatracing-headings six-field block, the twentieth block in this section, and the appended telemetry_ledger block for TR-S4-neatracing-headings - MEASURED, duration_ms 588395, context_tokens_delivered 4984, tool_executions 402, validation 4 of 4 passed'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - 19 of 19 passed, 3023 ms wall, exit 0'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - 47 of 47 passed, 4004 ms wall, exit 0'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed, 2656 ms wall, exit 0'
    - 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, 126 ms wall, exit 0'
    - 'plans/neatracing-voxel-racer.plans.md - the paused lane whose Phase 5 and Step 30 headings were re-read against AC-05D and carry the bare PLANNED token, with every other byte preserved'
    - 'scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the twentieth telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-neatracing-headings.json'
    - 'logs/slice-ledger/tool-executions.jsonl - the slice observation counter - 402 total, 397 completed, 5 failed, 6 sessions observed, bucket mix edit 53 / exec 87 / other 41 / read 111 / search 110'
    - 'logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA'
    - 'logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review'
    - 'scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set'
```

### TR-S4-activation-green — The activation is verified, not merely applied

```yaml
slice_summary:
  slice_id: TR-S4-activation-green
  outcome: pass
  decisions:
    - 'The independent green was measured by this closure lane and not inherited: the four declared Step-05 validation commands all ran inside this closure and all four exited 0 - 19 of 19, 47 of 47 and 4 of 4 across the three focused suites plus the plan-sync validator at 0 errors and 0 warnings - 70 tests passed, 0 failed, 0 skipped - with all four ambient TURSO_* variables cleared in the same invocation as each command.'
    - 'The per-command durations are not available: the delegated validation runner reported the exit code, the suite and test counts and the verdict text but did not capture the per-command wall-clock figures, so every validation results entry carries a null duration_ms - an unavailable counter is null and never 0.'
    - 'The dispatch record was confirmed current before the sanctioned writer ran: the record in place at the first check carried dispatch_seq 18087 and started_monotonic_ns 0xecc4c88ade30, and the observation log carried the rows for this slice_id at seq 18105 to 18107, inside the seq range of that log - so the known-stale pair (dispatch_seq 15613 and started_monotonic_ns 0xdd9d604dd7b8, written 2026-12-01T10:59:37.539Z) was never the measurement base.'
    - 'The RAG route used was the plan-mandated fresh-process fallback: the live get_slice_context on the workflow MCP server returned the plan packet with an empty corpus context (chunks empty, token_count 0, dense_state null, follow_up_refs empty) and usage.available false with unavailable_reason delivered_token_count_unavailable, the documented live-server defect, so a newly spawned node process called searchContext in scripts/mcp-semantic/tools/search-context.mjs with the same query the workflow MCP builds for this slice (activation verified not) and the same metadata filter - the plan-scope LIKE predicate OR-ed with the two files_to_change predicates.'
    - 'That fresh-process run returned 2454 tokens on the primary window with dense_state warm and rerank_state warm, and 2420 tokens on the acceptance-criteria window (every one ten) with dense_state warm and rerank_state warm - the two windows sum to the delivered context_token_count 4874 with token_count_measured true, and the whole measurement was reproduced exactly by a second fresh-process run in this closure.'
    - 'The measured duration_ms 60918 is the dispatch window of the closure lane: the fresh-process measurement re-stamped the transient dispatch record at 2026-12-01T15:41:48.148Z with dispatch_seq 18152, started_monotonic_ns 0xed035732d67c and context_tokens_delivered 4874, and the sanctioned writer computed the duration from that same current record and then removed the record.'
    - 'The delivered context_tokens counter is available in this closure: the dispatch record carried context_tokens_delivered as the number 4874, so usage.token_usage.available is true with unavailable_reason null, while the prompt, completion and total token sub-counters stay null and are never reported as 0.'
    - 'The registration-surface pointer was advanced as the first act of this closure: plans/README.md line 7 and plans/Roadmap.md line 26 still named TR-S4-neatracing-headings as the active slice while that slice was already DONE, so both surfaces were advanced to name TR-S4-activation-green as the active slice and to read that STEP 05 FIRST FOUR SLICES ARE DONE - this is the wave-end advance that AC-05E owns - and the trigger-phrase lines at plans/README.md line 5, plans/README.md line 18 and plans/Roadmap.md line 32 were left untouched.'
    - 'The second pointer refresh is owned by this closure too: AC-05E requires the index entry and the roadmap entry to be re-read after the last slice closes and to still name the live shape and the live boundary, so after the Step-05 flip both surfaces were re-read and advanced a second time to name Step 05 as DONE with all five of its slices closed and the live boundary as the blocked compaction lane TR-S3-compact in Step 03 - both advances are attributed in the tracker evidence.'
    - 'The AC-05D contract was re-read against the live bytes: plans/neatracing-voxel-racer.plans.md line 266 carries the bare PLANNED token on the Phase 5 heading and line 387 carries it on the Step 30 heading, so the PHASE_PATTERN and the STEP_PATTERN in mcp-plan-utils.mjs read the paused lane as paused, and this closure did not touch plans/neatracing-voxel-racer.plans.md or plans/neatracing-voxel-racer.logs.md.'
    - 'The compaction lane remains blocked: its uncommitted inserted region was re-measured at this closure with git diff --numstat over plans/neatracing-voxel-racer.logs.md, which reports 315 insertions and 0 deletions, and that figure is recorded as a fresh measurement and not trusted as a carried-forward constant - and scripts/telemetry/log-compaction.mjs and scripts/telemetry/log-compaction.test.mjs still do not exist, so TR-S3-compact stays PLANNED and blocked pending the user commit, and closing Step 05 does not close Phase 2.'
    - 'No compaction ran in this closure: the paused NeatRacing companion log was not compacted, not trimmed and not rewritten.'
    - 'otel_state is NO-DATA while measurement_state is MEASURED: the three telemetry jsonl files are 0 bytes, so the layer-A OpenTelemetry leg carries no record for this window, and the measurement of the slice is repo-owned and available.'
    - 'The failed_executions of 3 in usage.tool_executions are three failed tool-execution outcomes inside the observation log of the slice and not validation failures - the validation block of this slice reports 4 of 4 passed and 0 failed.'
    - 'The tool_executions counter is slice-ID-scoped lifetime and not dispatch-window-scoped: the writer filters the observation log by slice_id alone, so the 139 span 5 sessions, and the counter is reported as the writer produced it and is not windowed.'
    - 'The code-coverage sub-gate errors on the absent git-ignored coverage/coverage-exemptions.json - the known tooling defect, not a defect of this slice - so no coverage percentage is reported and it is unavailable, not owed.'
    - 'The four-category lean telemetry review was read-only over the fixed read-set: no new collector, ledger, tool or subagent was created for it and it never re-ran code-level validation.'
    - 'Only this closure moved a status token: TR-S4-activation-green flipped WIP to DONE, Step 05 flipped WIP to DONE, and PHASE 2 stays WIP with Step 03 still PLANNED and blocked - so the Single Active WIP Rule is preserved and no second plan in plans/ holds a top-level WIP.'
    - 'This closure wrote exactly four files - the two registration surfaces plans/README.md and plans/Roadmap.md, and the tracker pair plans/telemetry-repair.plans.md and plans/telemetry-repair.logs.md - and nothing else.'
  duration_ms: 60918
  context_tokens: 4874
  tool_executions: 139
  evidence:
    - 'plans/telemetry-repair.plans.md - the `## Latest validation evidence` TR-S4-activation-green closure record with the four-category lean telemetry review, and the refreshed `## Handoff query` naming the live boundary'
    - 'plans/telemetry-repair.logs.md - the `## Slice summaries` TR-S4-activation-green six-field block, the twenty-first block of that section, and the appended telemetry_ledger block for TR-S4-activation-green - MEASURED, duration_ms 60918, context_tokens_delivered 4874, tool_executions 139, validation 4 of 4 passed'
    - 'plans/telemetry-repair.logs.md - the `## Step compression records` entry for Step 05 with the step-level four-category lean telemetry review'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs - 19 of 19 passed, exit 0'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs - 47 of 47 passed, exit 0'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs - 4 of 4 passed, exit 0'
    - 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - PASS plan sync with 0 errors and 0 warnings, exit 0'
    - 'plans/README.md and plans/Roadmap.md - the two registration surfaces whose pointers this closure advanced, then re-read after the last slice closed'
    - 'plans/neatracing-voxel-racer.plans.md - the paused lane whose Phase 5 and Step 30 headings were re-read and still carry the bare PLANNED token'
    - 'scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the twenty-first telemetry_ledger block and removed the transient dispatch record logs/slice-ledger/dispatch/telemetry-repair__TR-S4-activation-green.json, which carried context_tokens_delivered 4874'
    - 'logs/slice-ledger/tool-executions.jsonl - the slice observation counter - 139 total, 136 completed, 3 failed, 5 sessions observed, bucket mix edit 4 / exec 38 / other 35 / read 25 / search 37'
    - 'logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA'
    - 'scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set'
```

### TR-S6-duration-red — The producer's own existing .mjs suite carries the RED contract for the re-stamped base

```yaml
slice_summary:
  slice_id: TR-S6-duration-red
  outcome: pass
  decisions:
    - 'The red contract was measured and not assumed: the declared validation command `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` exited 1 with `Test Suites 1 failed, 1 total` and `Tests 2 failed, 19 passed, 21 total` in 3.203 s, and both failures are assertion failures inside the new duration-base RED contract describe block and not a module-resolution error, a SyntaxError or a ReferenceError - so the stop condition of the step, that a red run which failed for a reason other than the missing implementation is not a red contract, is discharged.'
    - 'RED-1 failed on the base exactly as the contract demands: the second dispatch of the same slice identity carried `started_monotonic_ns` `0xf0f23c7e87ac` where the first dispatch carried `0xf0f23b829d70`, so the producer re-stamped the base instead of preserving it - this is the R11 defect itself, observed inside the suite of the producer.'
    - 'RED-2 failed on the same base while the currency signals already matched: `dispatchSeq` was already 1 and `delivered` was already 42, so the heartbeat-currency half of the contract is observed to work and the base-preservation half is the only violation - and RED-2 shares the root cause of RED-1 and is not yet an independent red signal, which is disclosed rather than papered over.'
    - 'All nineteen pre-existing cases in the same file stay green: the archive-retention block, `findArchivedSliceDescriptor`, `deriveLogsPath` and the `get_slice_context` defensive branches all passed, so the red contract was added without regressing the baseline of the file, and the red cases sit before the green guards in the file, which satisfies the AC-06R placement clause.'
    - 'The legacy duration semantics are disclosed and not hidden: the measured `duration_ms 326871` is the last-re-stamp window and not the slice window - `writeDispatchRecord` (`scripts/telemetry/telemetry-contract.mjs:775-800`, the fallback at `:783-788`) stamps a fresh `started_monotonic_ns` from `process.hrtime.bigint()` whenever the caller omits one, the one caller `produceSliceDispatch` (`scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:956`) never passes one, and `get_slice_context` (`:1229`) fires it on every heartbeat for the same slice identity.'
    - 'The writer (`scripts/telemetry/write-slice-ledger.mjs:804`) measured from the last re-stamp, which was the hook heartbeat of this closure lane at 11:52:09, and not from the first dispatch of the slice, so the figure understates the true slice window - a figure measured from the first dispatch would be larger and no such figure is claimed - and these semantics change the moment `TR-S6-duration-producer` lands.'
    - 'The measured ledger was written by the sanctioned writer and not by hand: `scripts/telemetry/write-slice-ledger.mjs` was invoked through an argv-array spawn with all four ambient `TURSO_*` variables cleared in the same invocation, it appended the twenty-second `telemetry_ledger` block to `plans/telemetry-repair.logs.md`, it removed the transient dispatch record, and it reported the residue prune with 14 inspected, 0 removed and 14 kept.'
    - 'The RAG route used was the plan-mandated fresh-process fallback: the live `pre_execute_hook` on the workflow MCP server returned an empty corpus context (chunks empty, token count 0, dense state null, usage unavailable with `delivered_token_count_unavailable`), the documented live-server defect, so a freshly spawned node process measured the same window at 4488 delivered tokens with `token_count_measured true`, `dense_state warm` and 2 assembled chunks - the fresh-process route is the authoritative measurement and the fabricated zero of the live route is the defect, not a measurement.'
    - 'The `context_tokens` counter is measured at 4488 and the delivered-token counter of the ledger is unavailable: the 4488 is the fresh-process measurement of the delivered context window, while `usage.token_usage.context_tokens_delivered` is null with the reason `delivered_token_count_unavailable` because the dispatch record in place at write time carried a null delivered count - the two figures disagree by design and the disagreement is disclosed rather than papered over - and the `prompt_tokens`, `completion_tokens` and `total_tokens` sub-counters stay null, so no model-consumption cost is claimed for them.'
    - 'The `tool_executions` counter is 129 and is slice-ID-scoped lifetime and not dispatch-window-scoped: the writer filters `logs/slice-ledger/tool-executions.jsonl` by `slice_id` alone, so the 129 spans 5 sessions across sequence 18885 through 19013 and includes the pre-dispatch era, and it is reported as the writer produced it and is not described as a window count.'
    - 'The two `outcome failed` rows in the observation log are attributed and neither is a defect of this slice: sequence 18911 in session `e7bcd5a6d98c` in the `edit` bucket is the edit failure of the red lane, and sequence 18985 in session `6197262d26c4` in the `other` bucket is a delegated-session failure - and the session-to-agent mapping for the second row is inferred and not proven.'
    - '`otel_state` is NO-DATA while `measurement_state` is MEASURED: `logs/telemetry/log.jsonl`, `logs/telemetry/metric.jsonl` and `logs/telemetry/trace.jsonl` are all 0 bytes, so the layer-A OpenTelemetry leg carries no record for this window, and `logs/telemetry/settings.json` reports the telemetry layer enabled with all three signals true and the `jsonl` exporter configured, which is the settings-vs-content anomaly of the four-category review.'
    - 'The four-category lean telemetry review is recorded in the `## Latest validation evidence` of the tracker: it was read-only over the fixed read-set, it never re-ran code-level validation, and it created no new collector, ledger, tool or subagent.'
    - 'The measured run and the read-only summary were both delegated: a fresh runner agent ran the one declared validation command and a fresh summary agent produced the read-only changed-file and risk summary, so this closure did not complete on a zero-delegation path.'
    - 'The two registration surfaces were advanced in the same act as the status flip: `plans/README.md:7` and `plans/Roadmap.md:26` now name `TR-S6-duration-red` as [DONE] and `TR-S6-duration-producer` as the live [WIP] boundary, and the three `tool calls` trigger phrases were left untouched and re-measured after the advance.'
    - 'This closure wrote no production byte and no test byte: the red contract file `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` was already on disk, authored by `03-red-testing`, and is byte-unchanged by this closure - the producer file `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs` belongs to `TR-S6-duration-producer` and was not touched, and the helper `scripts/telemetry/telemetry-contract.mjs` and the writer `scripts/telemetry/write-slice-ledger.mjs` were not touched either.'
    - 'The flakiness exposure of the red signal is disclosed: the only timing dependency in the fixture is a 5 ms delay between the two dispatches, whose sole exposure is a spurious green on a host with a coarse monotonic timer, and `dispatchSeq` 1 is consistent with `countObservationLines` because the observation log is empty at the first write and carries one line at the second.'
    - 'No coverage percentage is claimed for the owned file: it is unavailable and not owed, because the `code-coverage` sub-gate errors on the absent git-ignored `coverage/coverage-exemptions.json`, and this closure ran no suite of its own besides the one declared slice validation command.'
    - 'The next boundary is `TR-S6-duration-producer` (`goal implementing`, write set exactly one file, `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`): it reads the base already on disk for the slice identity and passes it through, leaving the helper byte-unchanged, and the suggested next agent is `04-implementing`.'
  duration_ms: 326871
  context_tokens: 4488
  tool_executions: 129
  evidence:
    - 'plans/telemetry-repair.plans.md - the `## Latest validation evidence` TR-S6-duration-red closure record with the four-category lean telemetry review and the refreshed Handoff query'
    - 'plans/telemetry-repair.logs.md - the `## Slice summaries` TR-S6-duration-red six-field block, the twenty-second block of that section, and the appended telemetry_ledger block for TR-S6-duration-red - MEASURED, duration_ms 326871, tool_executions 129, validation 21 total with 2 failed and 19 passed'
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - exit 1, 2 failed of 21, both by assertion, 19 pre-existing cases green'
    - 'scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - the RED contract block with RED-1 and RED-2, placed ahead of the pre-existing green guards'
    - 'scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs - the producer, produceSliceDispatch, the call site that never passes a base'
    - 'scripts/telemetry/telemetry-contract.mjs - the untouched helper, writeDispatchRecord and its re-stamp fallback'
    - 'scripts/telemetry/write-slice-ledger.mjs - the sanctioned writer that produced the twenty-second telemetry_ledger block and removed the transient dispatch record'
    - 'logs/slice-ledger/tool-executions.jsonl - the slice observation counter - 129 total, 127 completed, 2 failed, 5 sessions observed, bucket mix edit 3 / exec 16 / other 16 / read 51 / search 43'
    - 'logs/telemetry/log.jsonl, logs/telemetry/metric.jsonl and logs/telemetry/trace.jsonl - the layer-A OpenTelemetry leg - all three 0 bytes, which is why otel_state is NO-DATA'
    - 'logs/telemetry/settings.json and logs/telemetry/probe-attribution-sources.json - the signal availability posture and the attribution provenance for the four-category lean telemetry review'
    - 'plans/README.md and plans/Roadmap.md - the two registration surfaces advanced by this closure'
    - 'scripts/agent-customization/gates/slice-ledger.gate.mjs - the gate that enforces the six-field contract over the closed-slice set'
    - 'scripts/agent-customization/gates/cortex-index.gate.mjs - the freshness gate, index_fresh true with empty stalePaths for the plan and the completed-plan families'
```

### TR-S6-duration-producer — The producer contract preserves the first base and refreshes the heartbeat signals

```yaml
slice_summary:
  slice_id: TR-S6-duration-producer
  outcome: pass
  decisions:
    - 'Outcome pass is evidenced, not asserted: the declared command `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` was run by the TR-S6-duration-green closure lane with all four ambient TURSO_* variables cleared and exited 0 with 21 of 21 tests passed in 2.585 s, which discharges the single reason this outcome was previously partial - the absence of a green run.'
    - 'Key design choice: `produceSliceDispatch` reads the dispatch record already on disk for the slice identity through `readDispatchRecord` and passes that base through as `started_monotonic_ns`, so the first base survives every heartbeat while `dispatch_seq` and `context_tokens_delivered` still refresh each heartbeat; the helper `scripts/telemetry/telemetry-contract.mjs` stays byte-unchanged, so its `process.hrtime.bigint()` re-stamp fallback is now reached only by a first dispatch.'
    - 'Essential caveat: `context_tokens` is unavailable and is recorded as null because the ledger `usage.token_usage` is `available false` with the reason `delivered_token_count_unavailable`; the measured `duration_ms` 387493 is a preserved-base window over a base that predates the fix and is not comparable with the 326871 last-re-stamp window of the red slice, and `tool_executions` 213 is slice-ID-scoped lifetime, not a dispatch-window count.'
  duration_ms: 387493
  context_tokens: null
  tool_executions: 213
  evidence:
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - the declared validation command, run with the four ambient TURSO_* variables cleared in the same invocation, exit 0, 21 passed of 21, 2.585 s'
    - 'plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S6-duration-producer, measured, status [DONE], duration_ms 387493, tool_executions 213, validation 111 total, 111 passed, 0 failed, and the declared command passed at 2585 ms'
    - 'scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - the red contract cases RED-1 and RED-2 now green at 21 of 21, the independent behavior proof that a second dispatch preserves the first started_monotonic_ns while dispatch_seq and context_tokens_delivered still refresh each heartbeat; the producer scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs and the byte-unchanged helper scripts/telemetry/telemetry-contract.mjs'
    - 'coverage/shared-validation.json - the shared-validation gate artefact refreshed at 2026-12-01T18:22:24.885Z, the direct suite 21 of 21 passed and the .ts suite 90 of 90 passed with exit 0, build and lint skipped as out of scope'
    - 'logs/slice-ledger/tool-executions.jsonl and logs/slice-ledger/dispatch/telemetry-repair__TR-S6-duration-producer.json - the measured telemetry, tool_executions 213 slice-ID-scoped lifetime over 5 sessions with 211 completed and 2 failed, duration_ms 387493 as a preserved-base window over base 0xf3112d29e03c, and context_tokens null with the ledger reason delivered_token_count_unavailable'
```

### TR-S6-duration-green — The narrowed lane is verified, the summaries are recorded and the registration surfaces are re-pointed

```yaml
slice_summary:
  slice_id: TR-S6-duration-green
  outcome: pass
  decisions:
    - 'Outcome pass is evidenced by the four declared validation commands of the step, all green in one lane with the four ambient TURSO_* variables cleared: the producer direct suite 21 of 21 in 2.585 s, the untouched-helper guard 71 of 71 in 0.35 s, the consumer guard 43 of 43 in 4.978 s, and the plan-sync validator exit 0 with 0 errors and 0 warnings in 110 ms - so 135 tests passed, 0 failed and 0 skipped, and the validation block of the ledger records that exactly.'
    - 'Key design choice: the fix is proven by the same two cases that were red at TR-S6-duration-red - RED-1 and RED-2 now pass inside the suite of the producer - so a second dispatch of a slice identity preserves the first started_monotonic_ns while dispatch_seq and context_tokens_delivered are still refreshed from every heartbeat, and no new test file was added for that proof.'
    - 'Essential caveat: `context_tokens` is unavailable and is recorded as null because the ledger `usage.token_usage` is `available` false with the reason `delivered_token_count_unavailable`; the measured `duration_ms` 2512916 is a first-dispatch window over base 0xf50ce9cb690c, proven to survive a second heartbeat, and is not comparable with the 326871 last-re-stamp window of the red slice or the 387493 preserved-base window of the producer; `tool_executions` 691 is slice-ID-scoped lifetime over 25 sessions, not a dispatch-window count.'
  duration_ms: 2512916
  context_tokens: null
  tool_executions: 691
  evidence:
    - 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - the declared validation command, exit 0, 21 passed of 21, 2.585 s; npm run jest:mjs -- --runTestsByPath scripts/telemetry/telemetry-contract.test.mjs - the untouched-helper guard, exit 0, 71 passed of 71, 0.35 s; npm run jest:mjs -- --runTestsByPath scripts/telemetry/write-slice-ledger.test.mjs - the consumer guard, exit 0, 43 passed of 43, 4.978 s; node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md - the plan-sync validator, exit 0, 0 errors and 0 warnings, 110 ms'
    - 'scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs - the RED-1 and RED-2 duration-base contract cases that were red at TR-S6-duration-red and are now green inside the suite of the producer, the independent proof that a second dispatch preserves the first started_monotonic_ns; scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs - the producer with the preserved started_monotonic_ns and the refreshed dispatch_seq'
    - 'plans/telemetry-repair.logs.md - the appended telemetry_ledger block for TR-S6-duration-green, measured, status [DONE], duration_ms 2512916, tool_executions 691 as slice-ID-scoped lifetime, validation 135 total with 135 passed and 0 failed, and context_tokens null with the ledger reason delivered_token_count_unavailable'
    - 'logs/slice-ledger/tool-executions.jsonl - the slice observation counter, 691 total, 681 completed, 10 failed across 25 sessions, the 10 failed rows being 8 other-bucket rows from earlier sessions and the 2 corrected rejected edits of this lane, with 4 exec rows mis-attributed to B3-impl at sequence 20374 so the counter under-counts; logs/slice-ledger/dispatch/telemetry-repair__TR-S6-duration-green.json - the transient dispatch record with dispatch_seq 20327 and base 0xf50ce9cb690c'
    - 'coverage/shared-validation.json - the shared-validation gate artefact refreshed at 2026-12-01T18:22:24.885Z, the direct suite 21 of 21 and the .ts suite 90 of 90 with exit 0, build and lint skipped, the repository-side proof that the direct suite is green'
```

### TR-S7-corpus-diagnose — The live corpus route is reproduced and the two reason tokens are proven to be one cause and one symptom

```yaml
slice_summary:
  slice_id: TR-S7-corpus-diagnose
  outcome: pass
  decisions:
    - 'The diagnosis is bounded to the one measured cause: the producer corpus search carries no explicit `databasePath`, so `resolveDatabasePath()` falls through to the ambient placeholder `libsql://your-db.turso.io`, the libsql client throws HTTP 404 and the producer `catch` converts the throw into `corpus_search_failed` - the two reason tokens are one cause and one symptom and not two defects - `corpus_search_failed` is the cause-side token emitted by the producer `catch` at `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:1633-1634` (the token itself at `:206`) and `delivered_token_count_unavailable` is the symptom-side token emitted by the writer at `scripts/telemetry/write-slice-ledger.mjs:177` (emitted at `:817`) because `context_tokens_delivered` was null, so no second independent fix is invented for the counter.'
    - 'The live MCP route was measured red twice in this instance and the route is named for every figure: the long-lived `neataptic-workflow-mcp:get_slice_context` route returned `chunks: []`, `token_count: null`, `token_count_measured: false`, `unavailable_reason` `corpus_search_failed`, `usage.available` false and `context_tokens_delivered` null; the first call was bracketed at 12 268 ms (T0 19-08-37.686 to T1 19-08-49.954, an upper bound that carries the harness turn) and the second was measured tight at 7 808 ms (T0 19-08-59.970 to the dispatch-record write of the server at 19-09-07.778), with the dispatch sequence advancing 21787 -> 21800 -> 21803.'
    - 'The fresh-process route was measured as the control and is reported as a separate route: the A/B/C experiment was re-used from the already-measured plan record and re-run in three separate node processes - leg A (ambient `TURSO_*` present, no explicit path) threw `LibsqlError` `SERVER_ERROR - Server returned HTTP status 404` after 10 652 ms, leg B (ambient present, explicit `databasePath` = the repository local index) was OK after 6 310 ms with 2 chunks and 2 286 tokens, 2 chunks and 2 363 tokens and an assembled 1 chunk and 4 649 tokens with dense warm and rerank warm, and leg C (all four ambient `TURSO_*` cleared, no explicit path) was OK after 5 589 ms with a `core_hash` identical to leg B (378859FE for the primary query and AA406487 for the AC query) - so the only variable is the missing explicit path and the corpus is proven warm and non-empty.'
    - 'The missing path is measured at the call site and not inferred: the spy wrapped the real `searchContext` and recorded `databasePath_key_present` false in all three legs, so the producer options object carries no `databasePath` key on the primary query and on the test-file query alike.'
    - 'The figures of the authoring instance are reported as the measured values they are and not as assertions: the 11 182 ms throw and the 1 839 ms success are quoted from the already-measured A/B/C record of the plan, the second instance 4 751 ms throw and 2 335 ms success are quoted from the same record, and the figures differ across instances without contradiction because every instance agrees the corpus is warm and non-empty and the only variable is the missing explicit path.'
    - 'The `context_tokens` counter is unavailable and is recorded as null with its reason and never as 0: the delivered-token count of the live route is null because the corpus search failed with the reason `corpus_search_failed`, and the 4 649 tokens measured in leg B are a control measurement of the probe and are not the delivered-token count of this slice; the appended ledger block carries the same null with the reason `delivered_token_count_unavailable`.'
    - 'The `duration_ms` 2406400 is a preserved-base window over base `0x106d8a3bc86ac` and is not the wall clock of a 2-hour slice and is not comparable with the 12 268 ms, the 7 808 ms, the 10 652 ms or the 1 839 ms figures, and the `tool_executions` 437 is slice-ID-scoped lifetime over 9 sessions and not a dispatch-window count.'
    - 'The diagnosis wrote no production byte and no test byte: the only two files touched are `plans/telemetry-repair.plans.md` and `plans/telemetry-repair.logs.md`; the producer, the corpus helper, the writer and both jest suites are byte-unchanged, the fix itself is not landed by this slice, and no `.env` byte, no dependency and no mutating git command was touched.'
  duration_ms: 2406400
  context_tokens: null
  tool_executions: 437
  evidence:
    - 'The live MCP route - `neataptic-workflow-mcp:get_slice_context` for `TR-S7-corpus-diagnose` on the live long-lived server, measured twice, returned an empty `chunks` array with `token_count: null`, `token_count_measured: false` and the reason token `corpus_search_failed`, at 12 268 ms bracketed and 7 808 ms tight - the route is named for every figure.'
    - 'The fresh-process route - the producer own `get_slice_context` handler invoked in three separately spawned node processes with a spy-wrapped real `searchContext` - leg A threw after 10 652 ms, leg B was OK after 6 310 ms with 4 649 delivered tokens and a warm dense and rerank state, and leg C was OK after 5 589 ms with a `core_hash` identical to leg B.'
    - 'The independent Tier-3 corroboration - `repo-cortex-scout`, read-only, wrote no file: the `cortex-index` gate passed with `index_fresh: true`, 1870 documents, 9 of 9 families fresh and empty `stalePaths`, and the `cortex-first-search` gate passed with `database_path` `C:\NeatapticTS\rag-index\data\turso-replica.sqlite`, 23 933 chunks, `corpus_mcp_alive: true` and `corpus_search_results: 3`, so a second independent live surface confirms the same A/B contrast - the ambient-placeholder route serves `corpus_search_failed` while the explicit-path route serves a non-empty corpus, and the hybrid configuration is healthy (RRF k=60, warm dense DiskANN, warm rerank, no fallback triggered).'
    - 'The two no-regression guards, run with the four ambient `TURSO_*` variables cleared in the same invocation: `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` exit 0, 21 passed of 21, 3.47 s; `npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` exit 0, 38 passed of 38, 0.558 s; `node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` exit 0, 0 errors and 0 warnings, 128 ms.'
    - 'The appended ledger block for `TR-S7-corpus-diagnose` in the `## Appended telemetry ledger blocks` section - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs`, not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 2406400`, `usage.token_usage.available: false`, `context_tokens_delivered: null`, `unavailable_reason: delivered_token_count_unavailable`, `usage.tool_executions.total: 437` and `validation` 59 total, 59 passed, 0 failed, 0 skipped.'
    - 'The static root-cause chain, line by line: `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:1617-1627` (the `baseOptions` object carries no `databasePath` key), `:1631` (the primary search), `:1642-1647` (the test-file query), `:1633-1634` and `:206` (the `catch` and the `corpus_search_failed` token), `scripts/mcp-semantic/tools/search-context.mjs:252` (the forwarding of `databasePath: options.databasePath`), `scripts/mcp-semantic/tools/cortex-db.mjs:113-119` (the documented precedence - an explicit path beats the ambient URL) and `:164-172` (the `resolveDatabasePath()` fallback to the ambient `TURSO_DATABASE_URL`), `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:711-750` (the `buildDeliveredTokenUsage` preconditions) and `scripts/telemetry/write-slice-ledger.mjs:177` and `:817` (the symptom-side token).'
```

### TR-S7-corpus-fix — The producer passes an explicit corpus path on every corpus search

```yaml
slice_summary:
  slice_id: TR-S7-corpus-fix
  outcome: pass
  decisions:
    - 'The repair is one explicit `databasePath` on every corpus search and not a second code path: the producer resolves the repository own index path inside the existing `loadSearchContext()` helper at `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:312-328` and places it on the options object as `databasePath: resolveDatabasePath(defaultDatabasePath)` at `:320`, so the ambient `TURSO_DATABASE_URL` placeholder `libsql://your-db.turso.io` can no longer select the corpus - the ambient placeholder was the one measured cause of the measured red and it is cured at its source rather than masked.'
    - 'The old path is removed in the same step and there is no dual path: the previous options object carried no `databasePath` key at all and relied on the ambient fall-through inside `resolveDatabasePath()`, and that reliance is gone - `resolveDatabasePath()` is still called, but with an explicit argument, so the ambient `TURSO_DATABASE_URL` branch at `scripts/mcp-semantic/tools/cortex-db.mjs:164-172` is unreachable from this call site and no legacy branch survives anywhere in the producer.'
    - 'The same explicit path also closes the second ambient contamination path: the `hasExplicitPath` gate at `scripts/mcp-semantic/tools/cortex-db.mjs:556-558` guards both the database-path resolution and the sync-config fallback, so the ambient `TURSO_SYNC_URL` can no longer be attached to a local-file client from this call site - one argument cures two contamination routes and no second fix is invented.'
    - 'The import surface is not widened and the startup cost is not paid: `resolveDatabasePath` is lazily dynamic-imported at `:313-315` and `defaultDatabasePath` at `:316-318`, `defaultDatabasePath` comes from `rag-index/init-schema.mjs` where `repoRoot` is derived from the module URL and is therefore CWD-independent, and the producer still carries no top-level `@libsql/client` import - the only occurrence of that string in the file is the JSDoc mention at `:294`.'
    - 'The observable contract is unchanged: the reason token `corpus_search_failed` at `:206`, the client token `client_unavailable` at `:216`, the `catch` at the `fetchSliceContext` tail, the response shape and the `buildDeliveredTokenUsage` at `:740` are all byte-unchanged, and the `search_context` tool signature is unchanged - a failed import or a failed search still degrades to the same reason token, so no consumer of the dispatch packet can observe a contract break.'
    - 'The primary search and the reserved test-file query share one options object: `baseOptions` is built at `:1663-1672` with `databasePath` at `:1671` and is spread into the primary loop at `:1674` and into the test-file query at `:1685-1690`, so no corpus search anywhere in this producer can reach the ambient placeholder - the default search function at `:354-356` forwards the same options object unchanged.'
    - 'The fresh-process route is the authoritative measurement and the live server route is not: the long-lived `neataptic-workflow-mcp` server predates this repair and still serves `corpus_search_failed`, and a fresh node process calling the producer own `get_slice_context` handler - built by `createWorkflowTools()` with no injected `searchContextFn`, so the real `defaultSearchContextFn` ran - returned `unavailable_reason: null`, `chunk_count: 2`, `token_count: 4925`, `token_count_measured: true`, `dense_state: warm` and `usage.available: true` with `context_tokens_delivered: 4925`, so every figure in this summary names its route.'
    - 'The delivered token counter is measured and is never 0: `context_tokens` is 4925, a measured value with `usage.token_usage.available: true` and `unavailable_reason: null`, which is the exact inversion of the measured red (`corpus_search_failed`, `chunks: []`, `token_count: null`, `available: false`) and is the first non-null delivered count this corpus route has produced.'
    - 'The `duration_ms` 4636020 is a preserved-base window and not the wall clock of any single command: it is not comparable with the 4.182 s and the 0.544 s suite figures, and the `tool_executions` 266 is the slice-ID-scoped lifetime over 10 sessions and not a dispatch-window count - both are reported as what they are and not as a slice wall clock.'
    - 'The write set is the producer plus the two tracker files for the mandated closure artefacts: the production change is exactly one file, `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`, and the only other files this act touched are `plans/telemetry-repair.plans.md` and `plans/telemetry-repair.logs.md` for the closure evidence and the summary and ledger pair - no `.env` byte, no dependency, no manifest and no mutating git command was touched.'
    - 'The `TR-S7-corpus-fix` summary and ledger pair are on disk and must not be duplicated: the `slice-ledger` gate refused the DONE token of this slice for a missing summary and a missing ledger, the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` produced the 26th ledger block and this act produced the 26th summary, so the green slice owns only the pairs the gate still names as missing and must not rewrite this pair - a second block for this slice would raise a `duplicate-summary` failure.'
  duration_ms: 4636020
  context_tokens: 4925
  tool_executions: 266
  evidence:
    - 'The fresh-process route - a freshly spawned node process called the producer own `get_slice_context` handler, built by `createWorkflowTools()` with no injected `searchContextFn` so the real `defaultSearchContextFn` ran, with the dispatch-record and observation-log paths overridden to a temporary directory - it returned `unavailable_reason: null`, `chunk_count: 2`, `token_count: 4925`, `token_count_measured: true`, `dense_state: "warm"`, `usage.available: true` and `usage.context_tokens_delivered: 4925` - the exact inversion of the measured red - and the route is named for every figure.'
    - 'The producer no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` exited 0 with 23 passed of 23 in 4.182 s, including the two red-contract cases of `TR-S7-corpus-red` which are now green, the first asserting a non-empty explicit `databasePath` on every corpus search and the second asserting that the path targets the repository local index and never the placeholder.'
    - 'The corpus helper no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` exited 0 with 38 passed of 38 in 0.544 s with the four ambient `TURSO_*` variables cleared in the same invocation; under the ambient environment the same file is 1 failed of 38 on the pre-existing `honors environment variables when building a client` case at `:169-203`, which neutralizes `TURSO_DATABASE_URL`, `TURSO_AUTH_TOKEN` and `TURSO_SYNC_INTERVAL` but not `TURSO_SYNC_URL`, and that file is in no slice write set and is an environmental observation and not a regression.'
    - 'The tracker-sync validator - `node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` exited 0 with 0 errors and 0 warnings.'
    - 'The slice-ledger gate over the final bytes - `node scripts/agent-customization/gates/slice-ledger.gate.mjs --plan=plans/telemetry-repair.plans.md --json` exited 0 with `pass: true`, `checked: 26`, `summary_blocks: 26`, `summaries_checked: 26`, `verdict: VERIFIED` and `failures: []`; before this act it refused this slice with a `missing-ledger` and a `missing-summary` failure, and the pair this act added is what turned it green.'
    - 'The consolidated Tier-1 gate - `neataptic-gate-mcp:run_gate_check` with `gate=slice-advancement` returned `pass: true` over seven sub-gates with `failedGates: []` and `timedOutGates: []`; the only errored sub-gate is `code-coverage`, which aborts at `scripts/agent-customization/gates/code-coverage.gate.mjs:385` with `SyntaxError: Unexpected token "c", "coverage/c"... is not valid JSON` because the git-ignored `coverage/coverage-exemptions.json` is absent from the worktree and the `loadExemptions()` fallback at `:383-385` then treats the path string itself as inline JSON - that is a tooling defect and not a content failure, and no coverage percentage is claimed.'
    - 'The appended ledger block for `TR-S7-corpus-fix` in the `## Appended telemetry ledger blocks` section - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` and not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 4636020`, `usage.token_usage.available: true`, `context_tokens_delivered: 4925`, `usage.tool_executions.total: 266` and `validation` 61 total, 61 passed, 0 failed, 0 skipped.'
    - 'The static line-by-line chain - `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:312-328` (the `loadSearchContext()` helper), `:313-315` and `:316-318` (the two lazy dynamic imports), `:320` (the resolved explicit path), `:354-356` (the default search function), `:1657` (the empty `baseOptions` initialiser), `:1662` (the path resolution inside the search try-catch), `:1663-1672` (the options object with `databasePath` at `:1671`), `:1674` (the primary loop) and `:1685-1690` (the reserved test-file query), `:206` (the `corpus_search_failed` token), `:216` (the `client_unavailable` token) and `:740` (the `buildDeliveredTokenUsage`), plus `scripts/mcp-semantic/tools/cortex-db.mjs:164-172` (the `resolveDatabasePath()` precedence) and `:556-558` (the sync-config gate) and `scripts/mcp-semantic/tools/search-context.mjs:252` (the forwarding of `databasePath: options.databasePath`).'
    - 'The red contract that this repair satisfies - `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` carries the two `TR-S7-corpus-red` cases physically present in the worktree and both are green over the final bytes, so the red slice owning slice closure remains owed and this slice has landed no change that would break it.'
```

### TR-S7-corpus-red — The producer's own existing .mjs suite carries the RED contract for the explicit corpus path

```yaml
slice_summary:
  slice_id: TR-S7-corpus-red
  outcome: pass
  decisions:
    - 'The red contract lives in the existing producer suite and no new test file was created: the two cases are physically present in `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs`, which imports the producer itself; they were measured red by assertion before the repair (never by a module-resolution or setup error), they are green over the final bytes, and the pre-existing cases of the same suite stay green at 23 passed of 23.'
    - 'The delivered-token counter of this slice was re-measured post-fix at closure and that is disclosed, not hidden: the first dispatch of this slice identity measured the counter as unavailable with the reason `delivered_token_count_unavailable`; the figure recorded here (4922) is a later post-fix measurement taken on the same slice identity and is not the figure the first dispatch produced, so the two facts stay distinct in the record.'
    - 'The route is named for every figure: the fresh-process route is the authoritative measurement (a freshly spawned node process calling the producer own `get_slice_context` handler, built by `createWorkflowTools()` with no injected `searchContextFn` so the real `defaultSearchContextFn` ran), and the live long-lived MCP route is the corroborating measurement; both routes return the same 4 922 delivered tokens for this slice identity, so the route label does not change the number here.'
    - 'The ambient `TURSO_DATABASE_URL` placeholder no longer selects the corpus: leg C2 (ambient present) and leg D (all four ambient `TURSO_*` variables cleared) returned the identical corpus on the fresh-process route (1 assembled chunk, token count 4 922), so the ambient placeholder is proven harmless on the producer route after the repair.'
    - 'The `context_tokens` counter is a measured number and never 0: 4 922 is measured with `usage.token_usage.available: true`, `token_count_measured: true`, `dense_state: warm`, `unavailable_reason: null` and `context_tokens_delivered: 4922`; it is the exact inversion of the measured red (`chunks: []`, `token_count: null`, `corpus_search_failed`, `available: false`).'
    - 'The `duration_ms` 7 614 975 is a preserved-base monotonic window and not a wall clock: it is measured from the first dispatch base `0x10a09dabe02b4` (the first dispatch of this slice identity on 2026-12-01 at 19:46, preserved across every producer heartbeat by the R11 contract), and it is not comparable with the 7 217 ms fresh-process latency, the 3 234 ms producer suite time or the 587 ms corpus suite time.'
    - 'The `tool_executions` 225 is the slice-ID-scoped lifetime over 6 sessions (222 completed, 3 failed) and not a dispatch-window count; the 3 failed rows are observation-log outcomes and not validation failures, and the ledger `validation.failed` is 0.'
    - 'This act wrote no production byte and no test byte: the only files touched are `plans/telemetry-repair.plans.md`, `plans/telemetry-repair.logs.md`, `plans/README.md` and `plans/Roadmap.md`; the producer, the corpus helper, the writer and both jest suites are byte-unchanged, no `.env` byte and no dependency was touched, and no mutating git command ran.'
    - 'The pair for this slice is the 27th pair and it was written exactly once: the `slice-ledger` gate named exactly two missing pairs (`TR-S7-corpus-red` and `TR-S7-corpus-green`) over its 26-slice in-scope set, the diagnose and fix pairs were not rewritten, and a second `slice_summary` block for this slice would raise a `duplicate-summary` failure.'
  duration_ms: 7614975
  context_tokens: 4922
  tool_executions: 225
  evidence:
    - 'The fresh-process route - a freshly spawned node process called the producer own `get_slice_context` handler for `TR-S7-corpus-red` and returned a non-empty corpus with `token_count: 4922`, `token_count_measured: true`, `unavailable_reason: null`, `dense_state: warm`, `usage.available: true` and `context_tokens_delivered: 4922` in leg C2 (ambient present, 7 217 ms) and in leg D (all four ambient `TURSO_*` cleared, 9 961 ms) - the route is named for every figure.'
    - 'The live MCP route - `neataptic-workflow-mcp:get_slice_context` for `TR-S7-corpus-red` on the live long-lived server returned the same 4 922 delivered tokens with a non-empty `chunks` array, so the live server now serves the fixed producer and the fresh-process route is authoritative and corroborated rather than contradicted.'
    - 'The producer no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` exited 0 with 23 passed of 23 and a jest-reported time of 3.234 s, including the two red-contract cases of this slice, which are now green.'
    - 'The corpus helper no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` exited 0 with 38 passed of 38 and a jest-reported time of 0.587 s with the four ambient `TURSO_*` variables cleared in the same invocation; under the ambient environment the same file is 1 failed of 38 on the pre-existing `honors environment variables when building a client` case (Windows `os error 123` at `cortex-db.mjs:281`), which is an environmental observation and not a regression.'
    - 'The tracker-sync validator - `node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` exited 0 with 0 errors and 0 warnings in 123 ms.'
    - 'The appended ledger block for `TR-S7-corpus-red` - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` and not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 7614975`, `usage.token_usage.available: true`, `context_tokens_delivered: 4922`, `usage.tool_executions.total: 225` and `validation` 61 total, 61 passed, 0 failed, 0 skipped.'
    - 'The transient dispatch record - `logs/slice-ledger/dispatch/telemetry-repair__TR-S7-corpus-red.json` carried `context_tokens_delivered: 4922` over the preserved base `0x10a09dabe02b4` and was removed by the sanctioned writer on closure.'
    - 'The closure verdicts - the `slice-ledger` gate over the final bytes, the one consolidated `slice-advancement` gate, the RAG refresh pair and the four-category lean telemetry review are recorded in `plans/telemetry-repair.plans.md` under `## Latest validation evidence` in the `TR-S7-corpus-green` closure entry.'
```

### TR-S7-corpus-green — The narrowed lane is verified, the summaries are recorded and the registration surfaces are re-pointed

```yaml
slice_summary:
  slice_id: TR-S7-corpus-green
  outcome: pass
  decisions:
    - 'Both declared jest suites ran green in one lane: the producer suite `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` at 23 passed of 23 (the two red cases of `TR-S7-corpus-red` and the green guards together, jest-reported 3.234 s) and the corpus suite `scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` at 38 passed of 38 (jest-reported 0.587 s, with the four ambient `TURSO_*` variables cleared in the same invocation) - 61 total, 61 passed, 0 failed, 0 skipped - so the path-precedence contract the fix relies on did not move; the plan-sync validator exited 0 with 0 errors and 0 warnings in 123 ms.'
    - 'The route is named for every figure: the fresh-process route is the authoritative measurement (a freshly spawned node process calling the producer own `get_slice_context` handler, built by `createWorkflowTools()` with no injected `searchContextFn` so the real `defaultSearchContextFn` ran) and the live long-lived MCP route is the corroborating measurement; the live route now agrees exactly with the fresh-process route (4 173 for the green slice, 4 922 for the red slice), so the previously documented anomaly - a live server that predates the repair - is no longer observed, and the fresh-process route is still the recorded authoritative reading per resolved decision #17.'
    - 'The ambient `TURSO_DATABASE_URL` placeholder is proven harmless on the producer route: leg A (ambient present) and leg B (all four ambient `TURSO_*` variables cleared) returned the identical corpus (3 chunks, token count 4 173) on the fresh-process route, so the one measured cause of the measured red no longer reaches the corpus route.'
    - 'The `context_tokens` counter is a measured number and never 0: 4 173 is measured with `usage.token_usage.available: true`, `token_count_measured: true`, `dense_state: warm`, `unavailable_reason: null` and `context_tokens_delivered: 4173`; no unavailable counter survives in this closure, and the reason tokens `corpus_search_failed` and `delivered_token_count_unavailable` remain in the code as the honest signal for a genuine corpus failure.'
    - 'The `duration_ms` 5 609 793 is a preserved-base monotonic window and not a wall clock: it is measured from the first dispatch base `0x10bdcc1000514` (preserved across every producer heartbeat by the R11 contract) and it is not comparable with the 6 518 ms and 7 591 ms fresh-process latencies, the 3 234 ms producer suite time or the 587 ms corpus suite time.'
    - 'The `tool_executions` 64 is the slice-ID-scoped lifetime over 3 sessions (64 completed, 0 failed) and not a dispatch-window count.'
    - 'Only the two missing pairs were recorded: the `slice-ledger` gate named exactly two missing pairs over its 26-slice in-scope set (`TR-S7-corpus-red` and `TR-S7-corpus-green`), so only those two six-field summaries and those two measured ledger blocks were written; the diagnose (25th) and fix (26th) pairs were not rewritten, because a second `slice_summary` block for either would raise a `duplicate-summary` failure - and all four six-field summaries now exist with the counter named `tool_executions` and the delivered-token counter carried as a measured number.'
    - 'The write set is the disclosed four-file deviation: `plans/telemetry-repair.logs.md`, `plans/telemetry-repair.plans.md`, `plans/README.md` and `plans/Roadmap.md`, because splitting the two registration surfaces from the tracker would leave them disagreeing with it, which is the R9 lesson; no production byte, no test byte, no `.env` byte, no dependency and no manifest was touched, and no mutating git command ran.'
    - 'The tracker-hygiene anomaly is disclosed and cured by this act: `TR-S7-corpus-fix` was `[DONE]` while its declared dependency `TR-S7-corpus-red` was `[WIP]`; this act closes the red slice, so no slice of Step 07 is `[DONE]` ahead of an open dependency any more.'
    - 'No coverage percentage is claimed: the `code-coverage` sub-gate inside the consolidated gate aborts with `SyntaxError: Unexpected token "c", "coverage/c"... is not valid JSON` because the git-ignored `coverage/coverage-exemptions.json` is absent from the worktree (`code-coverage.gate.mjs:385`); that is a tooling defect and not a content failure, it is recorded as a `gate_error`, and the verdict is unavailable rather than owed.'
    - 'Step 07 is flipped to `[DONE]` with all four slices `[DONE]` and the two registration surfaces are advanced in the same act - this is the ninth attributed advance, and the `tool calls` trigger phrases at `plans/README.md:5`, `plans/README.md:18` and `plans/Roadmap.md:32` were not rewritten.'
  duration_ms: 5609793
  context_tokens: 4173
  tool_executions: 64
  evidence:
    - 'The fresh-process route - a freshly spawned node process called the producer own `get_slice_context` handler for `TR-S7-corpus-green` and returned a non-empty corpus with `chunk_count: 3`, `token_count: 4173`, `token_count_measured: true`, `unavailable_reason: null`, `dense_state: warm`, `usage.available: true` and `context_tokens_delivered: 4173` in leg A (ambient present, 7 118 ms), in leg B (all four ambient `TURSO_*` cleared, 7 591 ms) and in leg C1 (the real dispatch directory, 6 518 ms) - the route is named for every figure.'
    - 'The live MCP route - `neataptic-workflow-mcp:get_slice_context` for `TR-S7-corpus-green` on the live long-lived server returned the same 4 173 delivered tokens with a non-empty `chunks` array, so the live server is serving the fixed producer and the fresh-process route is corroborated rather than contradicted.'
    - 'The producer no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` exited 0 with 23 passed of 23 and a jest-reported time of 3.234 s, including the two red-contract cases of `TR-S7-corpus-red`, which are green.'
    - 'The corpus helper no-regression guard - `npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` exited 0 with 38 passed of 38 and a jest-reported time of 0.587 s with the four ambient `TURSO_*` variables cleared in the same invocation; under the ambient environment the same file is 1 failed of 38 on the pre-existing `honors environment variables when building a client` case (Windows `os error 123` at `cortex-db.mjs:281`), which is an environmental observation and not a regression.'
    - 'The tracker-sync validator - `node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md` exited 0 with 0 errors and 0 warnings in 123 ms.'
    - 'The appended ledger block for `TR-S7-corpus-green` - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` and not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 5609793`, `usage.token_usage.available: true`, `context_tokens_delivered: 4173`, `usage.tool_executions.total: 64` and `validation` 61 total, 61 passed, 0 failed, 0 skipped.'
    - 'The transient dispatch record - `logs/slice-ledger/dispatch/telemetry-repair__TR-S7-corpus-green.json` carried `context_tokens_delivered: 4173` over the preserved base `0x10bdcc1000514` and was removed by the sanctioned writer on closure.'
    - 'The closure verdicts - the `slice-ledger` gate over the final bytes, the one consolidated `slice-advancement` gate, the RAG refresh pair and the four-category lean telemetry review are recorded in `plans/telemetry-repair.plans.md` under `## Latest validation evidence` in the `TR-S7-corpus-green` closure entry.'
```

### TR-S3-compact — The NeatRacing log is compacted into per-slice summaries - the tool and its test already exist as untracked files and are edited here, the commit precondition is cleared

```yaml
slice_summary:
  slice_id: TR-S3-compact
  outcome: pass
  decisions:
    - 'The tool and its test were edited and not created: `scripts/telemetry/log-compaction.mjs` (37 766 B) and `scripts/telemetry/log-compaction.test.mjs` (51 313 B) already existed as untracked files, and the own work of this slice was the F5 docblock correction plus the load-bearing ESM-flag requirement, with not one behavioural assertion changed - the red-then-green proof was reconstructed by replay (resolved decision #30) because a red phase cannot be re-created by removing a file that was never in the repository.'
    - 'The red state was replayed and measured red by assertion: the throwaway sandbox copy without `log-compaction.mjs` measured exit 1, `Test Suites: 1 failed, 1 total`, `Tests: 12 failed, 12 total` and zero module-resolution markers - every failure was a behavioural `expect(...).toEqual(...)` diff, so the contract was measured and not a crash.'
    - 'The actual log rewrite was performed by `TR-S3-green` and not by this slice - the own `PlanUpdate` record of the plan says so - and the rewrite is recorded in the 30th pair and in the Step-03 compression record, not in this one.'
    - 'The ten pointer batches are not re-pointed here: the log batches 164, 166, 167, 168, 169, 179, 183, 186, 188 and 189 dangle after the rewrite, and the re-pointing is owned by the own plan owner of the racer lane plus a follow-up racer-lane slice (resolved decisions #26 and #29) - the disclosure is owed in the `TR-S3-green` block, which is the third disclosure site.'
    - 'The counters are measured and never zero: `duration_ms` 31080302 is the preserved-base monotonic window measured by the sanctioned writer, `context_tokens` 4982 is the measured delivered-token count carried by the dispatch record, and `tool_executions` 2330 is the measured observation-ledger count of the writer (2250 completed, 80 failed) over 34 sessions.'
    - 'The tool and its test are still untracked: no mutating git command is authorized in this lane, so `scripts/telemetry/log-compaction.mjs` and `scripts/telemetry/log-compaction.test.mjs` remain untracked in `git status --porcelain -- plans/ scripts/` and are not yet part of the tracked set of the repository - a user commit owes them, and the compaction they performed is already in a tracked file.'
  duration_ms: 31080302
  context_tokens: 4982
  tool_executions: 2330
  evidence:
    - 'The compaction tool suite - `npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs` exited 0 with 12 passed of 12 and a jest-reported time of 16 645 ms over the final bytes.'
    - 'The required-settings baseline suite - `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs` exited 0 with 38 passed of 38 and a jest-reported time of 4 976 ms over the final bytes.'
    - 'The appended ledger block for `TR-S3-compact` - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` and not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 31080302`, `usage.token_usage.available: true`, `context_tokens_delivered: 4982`, `usage.tool_executions.total: 2330` and `validation` 2 total, 2 passed, 0 failed, 0 skipped.'
    - 'The transient dispatch record - `logs/slice-ledger/dispatch/telemetry-repair__TR-S3-compact.json` carried `context_tokens_delivered: 4982` over the preserved base `0x104ee0914001c` and was removed by the sanctioned writer on closure.'
    - 'The tool and the test file - `scripts/telemetry/log-compaction.mjs` (37 766 B) and `scripts/telemetry/log-compaction.test.mjs` (51 313 B), both untracked, both edited by this slice.'
```

### TR-S3-green — The compaction is useful, not merely smaller

```yaml
slice_summary:
  slice_id: TR-S3-green
  outcome: pass
  decisions:
    - 'The compaction ran for real and not in a rehearsal: the guarded tool `scripts/telemetry/log-compaction.mjs` was executed against the real target `plans/neatracing-voxel-racer.logs.md` with the six resolved summaries from the throwaway file `tmp/tr-s3-green-summaries.json` (12 728 B, BOM-free), and the precondition was re-measured at the moment of use - zero uncommitted lines in the target against head `7f22d220 step-06` - so the refusal path could not fire.'
    - 'The rehearsal came first and was throwaway: the real 11 635 036 B log was copied into a temporary directory, committed there and the tool was run against that copy, which measured exit 0 and `11635036 bytes became 12523 bytes`; the compacted output was read in full and matched the design before the real file was touched, and the temporary rehearsal directory was removed afterwards.'
    - 'The accounting settled on the file on disk: `bytes_before: 11635036`, `bytes_after: 12523`, `lines_before: 46489`, `lines_after: 139`, and the emitted `## Compaction accounting` reads the same two figures as the file on disk after the fixed-point settle. **The two line figures are the own segment counts of the tool (`text.split(/\r?\n/).length`), which is one more than the LF-terminated physical line count of the same file - 46 488 before and 138 after - so the emitted accounting of the tool is faithful and is not hand-edited.**'
    - 'The six summaries are the resolved six and not eight: `P5-S30-repin`, `P5-S30-red`, `P5-S30-damping`, `P5-S30-slip`, `P5-S30-green` and `P5-S30A-crossing-rebase` (resolved decisions #24 to #27, research section 3.7.5); `P5-S27A-green` and `P5-S27A-overlay` are not `slices:` entries in the racer tracker and naming either would add an `unknown-summary-slice` gate refusal, and `P5-S27A-red` and `11` are excluded with the loss disclosed instead.'
    - 'The loss is disclosed here, the third disclosure site: the excluded four ids carry 3 742 observation rows (`P5-S27A-green` 1 321, `11` 1 177, `P5-S27A-overlay` 898, `P5-S27A-red` 346) of the live ledger total, which was re-measured at 25 159 valid rows over 42 distinct ids at the moment of use, so the loss is 3 742 of 25 159 = 14.9 per cent; the 15.6 per cent of the research artefact was against a 23 914 row denominator, the numerator is stable and the denominator is live, and a row figure is a live measurement and never a carried constant.'
    - 'The ten pointer batches are disclosed as dangling and are not re-pointed: the full-body rewrite removes the narrative that carried the pointers of the ten verified log batches 164, 166, 167, 168, 169, 179, 183, 186, 188 and 189, so those pointers now dangle; the re-pointing is owned by the own plan owner of the racer lane plus a follow-up racer-lane slice (resolved decisions #26 and #29) and not by this plan, and the stale `TR-S1-red` pointer text disappears with the rewrite and is never re-quoted in a summary.'
    - 'Steps 31 and 32 ride in the `decisions` of the `P5-S30-repin` summary and no Phase-5 step-map re-cut was made: `plans/neatracing-voxel-racer.plans.md:328` and `:329` carry step 31 (the traction law) and step 32 (the docs-regen packet), `:387` carries the Step-30 heading, `:650` carries the Step-30A heading and `:829` and `:833` carry the lane status record and the `green_light: NOT GRANTED` verdict, so every paused-step boundary is recoverable from the compacted log alone (AC-03C).'
    - 'The six field contract is honoured and the counter is named `tool_executions`: every one of the six summaries carries the six content fields, every unavailable counter is `null` with its reason named in the `decisions` of its own summary and never 0, and no summary names the refused counter spelling.'
    - 'The forbidden-token and hex scans passed on the rendered output: no `sha256`, `sha1`, `md5`, `digest`, the refused counter spelling or `TR-S1-red` token survives and no 32-to-64 hex run survives, so no digest column and no raw archive was written.'
    - 'The compacted target now carries uncommitted bytes: `git --no-pager diff --numstat -- plans/neatracing-voxel-racer.logs.md` reads `119 46469`, so the own refusal path of the tool would fire on a second run over the same region until a user commit lands, and no mutating git command is authorized in this lane.'
    - 'The RAG index was not rebuilt: the user instruction for this act was explicit, and the Immediate RAG Refresh Rule of the `tracker-handoff` skill says a tracker write without a verified refresh is not a closed workstream, so the refresh is reported separately as an owed item against `00-helping` and the workstream is reported as `TASK_STATUS: PARTIAL` until it is done.'
  duration_ms: 1096389
  context_tokens: 4779
  tool_executions: 153
  evidence:
    - 'The two allow-listed commands - `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs` exited 0 with 38 passed of 38 (4 976 ms) and `npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs` exited 0 with 12 passed of 12 (16 645 ms), both run through the allow-listed validation relay.'
    - 'The compacted file on disk - `plans/neatracing-voxel-racer.logs.md` measures 12 523 bytes and 139 line segments (the own `text.split(/\r?\n/).length` count of the tool, which is one more than the 138 LF-terminated physical lines of the same file), carries the `## Slice summaries` heading, six `slice_summary:` YAML fences and the `## Compaction accounting` section, and its six summary ids match the six resolved ids exactly.'
    - 'The pre-flight - the throwaway summaries file was 12 728 bytes with no BOM, six summaries, no forbidden token, no hex run, every null counter named and marked, and six unique ids, and the pre-flight script reported `PRE-FLIGHT OK`.'
    - 'The appended ledger block for `TR-S3-green` - written by the sanctioned writer `scripts/telemetry/write-slice-ledger.mjs` and not hand-authored - with `measurement_state: MEASURED`, `duration_ms: 1096389`, `usage.token_usage.available: true`, `context_tokens_delivered: 4779`, `usage.tool_executions.total: 153` and `validation` 2 total, 2 passed, 0 failed, 0 skipped.'
    - 'The transient dispatch record - `logs/slice-ledger/dispatch/telemetry-repair__TR-S3-green.json` carried `context_tokens_delivered: 4779` over the preserved base `0x120334167c074` and was removed by the sanctioned writer on closure.'
    - 'The closure verdicts - the consolidated `slice-advancement` gate, the `slice-ledger` gate, the `stale-wip-plans` gate, the `log-completion-marker` gate, the four-category lean telemetry review and the owed RAG refresh are recorded in `plans/telemetry-repair.plans.md` under `## Latest validation evidence` in the `TR-S3-green` closure entry.'
```

## Step compression records

The region carries six step compression records — Step 01, Step 02, Step 04, Step 05, Step 06 and Step 03 — and no Step 07 record. Each record is a LOG-SIDE compression record; where the source says so, the plan keeps the step's own packet verbatim.

### Step 01 - R1 - repair the local/MCP database configuration, and restore the Single Active WIP lane

- **Status and goal** — status `[DONE]`, goal `implementing`, five slices, 12 h. Nothing was deleted from the plan: the Step-01 step packet, its objective, its stop conditions, its three required validations and its five slice packets remain VERBATIM in `plans/telemetry-repair.plans.md`, so this is the LOG-SIDE compression record and NOT a replacement for the plan's own step record. Each of the five slices (`TR-S1-db`, `TR-S1-gate`, `TR-S1-config`, `TR-S1-lane`, `TR-S1-green`) carries a six-field `slice_summary:` block in the `## Slice summaries` section above and a `telemetry_ledger:` block in the appended region at the END of this file.
- **Objective** — the explicit database path wins over any ambient `TURSO_*` value; the gate child inherits no `TURSO_*` variable; both tracked MCP files name the active lane with an empty `TURSO_AUTH_TOKEN`; the database URL resolves to the repository-anchored replica independently of the launch CWD; the competing lane's top-level `[WIP]` is demoted to `[PLANNED]` with every other byte preserved.
- **Slices and criteria** — `TR-S1-db` (AC-01A, the resolver and the repository-relative DB, 3 h, 1490 tool executions); `TR-S1-gate` (AC-01B, the sanitized gate child, 3 h, 600); `TR-S1-config` (AC-01C, the tracked MCP bindings, 2 h, 181); `TR-S1-lane` (AC-01E, the competing-lane demotion and the two registration surfaces, 2 h, 418); `TR-S1-green` (AC-01D, this roll-up, 2 h, 160).
- **Stop conditions** — no slice touched a file outside its own `files_to_change`; the repository-relative DB proof lives in the RESOLVER and never in a config string; the gate child inherits no ambient `TURSO_*` variable; every slice closed only after its own criterion was GREEN.
- **Tool-execution counts** — the five slice counters sum to 2849 executions (2804 completed), and `logs/slice-ledger/tool-executions.jsonl` records `outcome: failed` for 45 of them. The dispatch windows OVERLAP, so the sum is an UPPER BOUND on the step's distinct executions and NOT a distinct count; the log carries no per-execution detail, so the failures are reported as a COUNT WITHOUT per-execution attribution. Every slice-level failure they belong to was triaged and closed (the writer's PowerShell JSON-quoting defect and the rejected delegation call are captured in the learning log).
- **Required-validation verdicts** — the three allow-listed commands, all GREEN with the four ambient `TURSO_*` variables cleared in the same invocation: 5 of 5, 32 of 32 and 38 of 38, measured at 10751 ms, 2643 ms and 2514 ms. The one red run inside the step was the AMBIENT-class run of the third allow-listed command, which FAILED 1 of 38 on its FIRST execution under the inherited `TURSO_*` variables (native `libsql` Windows OS error 123) and PASSED 38 of 38 on the re-run with the four variables cleared — a PRE-EXISTING, UNMODIFIED case owned by `TR-S1-db` and NOT re-opened, and NOT a Step-01 regression, since the HEAD BASELINE proves 30 of 30 failing at HEAD under the SAME ambient posture, so the active change REDUCED the failure surface from 30 failures to 1.
- **Unavailable data** — the delivered context-token count is UNAVAILABLE for ALL FIVE Step-01 slices: `usage.token_usage.available: false` with `unavailable_reason: 'delivered_token_count_unavailable'` and `context_tokens_delivered: null`; an unavailable counter is NULL, NEVER 0. The four EARLIER Step-01 ledgers record `duration_ms: null` in EVERY `validation.results[]` entry because their recorded green evidence carried COUNTS and not per-command durations; this step's ledger is the FIRST to carry the REAL measured durations (10751 ms, 2643 ms, 2514 ms). `otel_state` is `NO-DATA` for this slice (the layer-A OTel leg carries no record) while `measurement_state` is `MEASURED`, so the slice window itself IS available.
- **Anomalies and open items** — the `slice-ledger` gate's `checked` count TRACKS the DONE set and therefore RISES as slices close (1 at `TR-S1-db`'s closure, 3 at `TR-S1-config`'s and at `TR-S1-lane`'s, 5 now), so an earlier closure's lower count is a SCOPE FACT and NOT a defect. The `code-coverage` exemptions tooling defect (`slice-advancement.gate.mjs:320` hard-codes the git-ignored `coverage/coverage-exemptions.json`) stayed UNOWNED through Step 01 and is routed to `00-helping` — a TOOLING error and NOT a content failure; the roll-up changed NO production byte, so that leg had nothing to measure.
- **Write set and gates** — TWO markdown trackers (the companion log and the plan) with NO production byte, NO test byte, NO dependency, NO new Jest project and NO generated-doc byte; only the three allow-listed commands, the ONE consolidated `slice-advancement` gate, the `slice-ledger` gate, `validate-plan-sync`, `stale-wip-plans` and the post-write RAG pair were run — no broad suite, no coverage matrix, no build, no lint. The five ledgers were produced by the sanctioned writer from the EXISTING dispatch records and the EXISTING `logs/slice-ledger/tool-executions.jsonl`, so NO new telemetry collector, ledger, tool or agent was created and NO subagent was dispatched by the roll-up; the three probes that settled the ambient-class failure were DIRECT invocations of the SAME three allow-listed commands.
- **Byte and line accounting** — BEFORE: the companion log measured 65322 bytes and 704 lines, measured immediately before this slice's tracker writes. AFTER: the companion log measures 81920 bytes and 777 lines, measured immediately after this section was written. The FINAL measurement (after this accounting line was itself edited in) is carried in the plan's `TR-S1-green` closure entry and in the closing instance's `structured-v1` output.
- **Next boundary** — the two registration surfaces (`plans/README.md`, `plans/Roadmap.md`) still name `TR-S1-green` as the active slice and `Step 01 [WIP]`, which is now STALE. NO slice owns those two files (this slice's write set is the companion log and the plan only), so the stale ACTIVE-SLICE TOKEN is CARRIED FORWARD to `01-planning` with the stale shape descriptors and the stale `tool calls` counter name already carried forward there.

### Step 02 - R2 and R4 the measurement posture, and R3 and R7 the closure-evidence contract

- **Status and goal** — status `[DONE]`, goal `implementing`, five slices, 16 h; Phase 1 is `[DONE]`. The plan-side compression is REAL, NOT a log-side note: the verbose Step-02 VALIDATION_EVIDENCE narrative in `plans/telemetry-repair.plans.md` (the `TR-S2-measure` green-validation and closure entries, the `TR-S2-models` packet-patch, verification-verdict, green-validation and closure entries, the `TR-S2-ledger` green-findings-patch and closure entries, and the `TR-S2-pointers` closure entry) is REPLACED BY CONCISE COVERAGE NOTES THAT POINT AT THIS LOG, WHILE THE `fix-loop:` MARKERS AND THE `fix_packet:` YAML BLOCK STAY VERBATIM IN THE PLAN — the `convergence-tracker` gate scans `## Latest validation evidence` for the markers and the fix packet is durable evidence. Each of the five slices (`TR-S2-measure`, `TR-S2-models`, `TR-S2-ledger`, `TR-S2-pointers`, `TR-S2-green`) carries a six-field `slice_summary:` block above and a `telemetry_ledger:` block in the appended region at the END of this file.
- **Objective** — every unavailable counter is NULL with a NAMED reason; the ledger gate can no longer report a VACUOUS green verdict; the six-field summary contract is published repository-wide under the `tool_executions` field name; the NeatRacing resume pointer names a slice that EXISTS (AC-02).
- **Slices and criteria** — `TR-S2-measure` (AC-02A, the named reason tokens and the NULL-never-zero posture, 4 h, 1201 tool executions); `TR-S2-models` (AC-02B, the model allow-list and the budget posture, 3 h, 597); `TR-S2-ledger` (AC-02C and AC-02D, the vacuity refusal and the published summary contract, 4 h, 553); `TR-S2-pointers` (AC-02E, the NeatRacing resume pointer, 2 h, 46); `TR-S2-green` (AC-02F, this roll-up, 3 h, 156).
- **Stop conditions** — the plan file and the companion log were owned by DIFFERENT slices and NO slice wrote outside its own `files_to_change`; NO counter was reported as 0 instead of NULL with a reason; the resume pointer names a slice that EXISTS; the step closed only after all five slices were `[DONE]`, each carrying a six-field summary and the four-category lean telemetry review.
- **Tool-execution counts** — the five slice counters sum to 2553 executions, an UPPER BOUND on the step's distinct executions and NOT a distinct count because the five Step-02 dispatch windows OVERLAP. `logs/slice-ledger/tool-executions.jsonl` records `outcome: failed` for 2 of the 156 executions inside `TR-S2-ledger`'s dispatch window; the log carries no per-execution detail, so failures are reported as a COUNT WITHOUT per-execution attribution.
- **Required-validation verdicts** — the four allow-listed commands, all GREEN with the four ambient `TURSO_*` variables cleared in the same invocation: 14 of 14, 90 of 90, 27 of 27 and 76 of 76, measured at 188 ms, 17812 ms, 4950 ms and 4537 ms, and re-measured by this roll-up at THIS closure instant. The one fix loop inside the step was `TR-S2-ledger` iteration 1, which FAILED on three green findings in the slice's OWN deliverable — a truthful MEASURED 0 was refused, an EMPTY `decisions` list and a reason-less NULL counter were accepted, and the opt-in trigger fired on a `## Slice summaries` heading inside a fence — and iteration 2 PASSED after all three were corrected, so the step carried ZERO open content failures at its close.
- **Unavailable data** — the delivered context-token count is UNAVAILABLE for ALL FIVE Step-02 slices (`usage.token_usage.available: false`, `unavailable_reason: 'delivered_token_count_unavailable'`, `context_tokens_delivered: null`); an unavailable counter is NULL, NEVER 0, and EVERY NULL is named EXPLICITLY by a decision in its own summary. The RAG context leg was unavailable for the same reason: `get_slice_context` for `TR-S2-green` returned an EMPTY `context.chunks` with `usage.available: false` and `unavailable_reason: delivered_token_count_unavailable`, so the slice ran on the plan text and the RAG packet alone. `otel_state` is `NO-DATA` for every Step-02 ledger while `measurement_state` is `MEASURED`. The COVERAGE PERCENTAGE is UNAVAILABLE and NOT OWED — the `code-coverage` sub-gate errors on the absent git-ignored `coverage/coverage-exemptions.json` (`slice-advancement.gate.mjs:320` -> `code-coverage.gate.mjs:385`), so no coverage number is claimed anywhere in this record.
- **Anomalies and open items** — the layer-A posture is ON while its streams are EMPTY: `logs/telemetry/settings.json` declares `enabled: true` with traces, metrics and logs all `true` and a `jsonl` exporter, yet `logs/telemetry/log.jsonl`, `logs/telemetry/metric.jsonl` and `logs/telemetry/trace.jsonl` are ALL 0 bytes — a posture-versus-content MISMATCH and NOT a slice defect. The `slice-ledger` gate's `checked` count TRACKS the DONE set and RISES at every closure (5 after Step 01, 7, 9, and 10 now), so an earlier closure's lower count is a SCOPE FACT and NOT a defect. DRIFT-1 implementation provenance: the deliverable bytes of `TR-S2-models` (3 files), `TR-S2-ledger` (4 files) and `TR-S2-pointers` (1 file) are UNSTAGED WORKTREE BYTES with NO RECORDED implementing lane, so those closures are recorded as VERIFIED-NOT-REWRITTEN and no lane may commit or rewrite them without a named owner, while `TR-S2-green` writes only two markdown trackers and therefore has NO such provenance issue. The `code-coverage` exemptions defect and the `shared-validation` node:test routing defect stayed UNOWNED through Step 02 and are routed to `00-helping`; the ambient `TURSO_*` contamination (native `libsql` Windows OS error 123) is an ENVIRONMENT fact and NOT a slice regression.
- **Write set and gates** — TWO markdown trackers (the companion log and the plan) with NO production byte, NO test byte, NO dependency, NO new Jest project and NO generated-doc byte; only the four allow-listed commands, the ONE consolidated `slice-advancement` gate, the `slice-ledger` gate, `stale-wip-plans`, `convergence-tracker` and the post-write RAG pair were run — no broad suite, no coverage matrix, no build, no lint. The five ledgers were produced by the sanctioned writer from the EXISTING dispatch records and the EXISTING `logs/slice-ledger/tool-executions.jsonl`, so NO new telemetry collector, ledger, tool or agent was created and NO subagent was dispatched by the roll-up. Each allow-listed command was run ONCE, directly, with the four ambient variables cleared in the same invocation, so no probe sweep and no redundant re-run was needed; the writer's JSON payload was handed over through its EXPORTED `main()` and an ENVIRONMENT VARIABLE, which avoided the known PowerShell native-argument defect on the FIRST attempt — no retry and no re-dispatch.
- **Byte and line accounting** — BEFORE: the companion log measured 122438 bytes and 1243 lines, measured immediately before this slice's tracker writes. AFTER: the companion log measures 138441 bytes and 1306 lines, measured immediately after this section was written and re-measured after this accounting line was itself edited in. The FINAL measurement is ALSO carried in the plan's `TR-S2-green` closure entry and in the closing instance's `structured-v1` output.
- **Next boundary** — the two registration surfaces (`plans/README.md:7`, `plans/Roadmap.md:26`) still carry a STALE active-slice token and the stale `tool calls` counter name; the token went STALE AGAIN at this closure because NO slice owns those two files, so they stay owned by `01-planning`. The `code-coverage` exemptions defect and the `shared-validation` node:test routing defect stay with `00-helping`, and the DRIFT-1 unowned bytes stay VERIFIED-NOT-REWRITTEN pending a named owner.

### Step 04 - R8 the shared sanitized-environment builder and the MCP process tree

- **Status and goal** — status `[DONE]`, goal `implementing`, mode `fresh-session`, `tdd_sequence: red-green`, `next_step: 5`, five slices, 10 h. Each of the five slices (`TR-S4-env-red`, `TR-S4-env-mcp`, `TR-S4-env-facade`, `TR-S4-env-helper`, `TR-S4-env-green`) carries a six-field `slice_summary:` block in the `## Slice summaries` section above AND a MEASURED `telemetry_ledger:` block in the `## Appended telemetry ledger blocks` section below, so the `slice-ledger` gate now verifies `checked: 16` with `pass: true` and `vacuous: false`.
- **Objective** — the MCP PROCESS TREE hands its children a SANITIZED ENVIRONMENT; the shared builder lives in ONE module; the gate consumes it through an IDENTITY RE-EXPORT rather than a behavioural copy; the RED CONTRACT was authored before any production byte and NEVER edited by an implementing slice (AC-04).
- **Slices and criteria** — `TR-S4-env-red` (AC-04R, the red contract in `scripts/agent-customization/mcp-env.test.mjs` with its four named cases RED-1 to RED-4, 1 h, 136 tool executions with 4 failed); `TR-S4-env-mcp` (AC-04A, the shared module plus the gate's identity re-export and the deletion of the gate-local copy in the SAME slice, 3 h, 304 with 5 failed); `TR-S4-env-facade` (AC-04B, the facade child at `mcp/lazy-facade-core.mjs:567` with `cwd: repoRoot` unchanged, 2 h, 132 with 1 failed); `TR-S4-env-helper` (AC-04C, the shell-free helper child at `mcp/mcp-utils.mjs:357` next to `shell: false` and the command shape unchanged, 2 h, 157 with 9 failed); `TR-S4-env-green` (AC-04D, this roll-up, 2 h, 325 with 3 failed).
- **Re-read evidence** — the red contract `scripts/agent-customization/mcp-env.test.mjs` still measures 7885 bytes and 217 lines with SHA-256 `1DC8E86CEC5258B1908A3ACEF3B2A688DB8661E3030B98922A3A1FD3B4616860` and mtime 2026-12-01 11:20:10 UTC, IDENTICAL to the `TR-S4-env-red` baseline, so NO implementing slice edited it. The four named cases are RED-1 (the shared module exposes `buildSanitizedEnv`), RED-2 (the gate re-exports the SAME FUNCTION OBJECT), RED-3 (a child spawned while `TURSO_DATABASE_URL` is set never receives it) and RED-4 (no `TURSO_*` entry survives whatever its case and every other variable the child needs is kept); the red was NON-VACUOUS — RED-1, RED-3 and RED-4 failed by ASSERTION against the pre-implementation baseline with ZERO uncaught `ERR_MODULE_NOT_FOUND`, and RED-2 failed with `Expected: undefined / Received: [Function buildSanitizedEnv]`. A fresh node process importing BOTH `scripts/agent-customization/mcp/neataptic-gate-mcp.mjs` and `scripts/agent-customization/mcp-env.mjs` measured `same_function_object: true` with `gate_type: 'function'`, zero leaked `TURSO_*` keys, `KEEP_ME` kept and the `undefined`-valued entry skipped, and the gate's main guard at `neataptic-gate-mcp.mjs:528-533` keeps the module import-safe. The three spawn surfaces: the gate child at `neataptic-gate-mcp.mjs:272` receives `env: buildSanitizedEnv()`; the facade child at `lazy-facade-core.mjs:567` receives `env: buildSanitizedEnv({ ...process.env, ...env })` with `cwd: repoRoot` UNCHANGED; the shell-free helper child at `mcp-utils.mjs:357` receives `env: buildSanitizedEnv(),` next to `shell: false` with the command shape unchanged.
- **Stop conditions** — the RED HOME was never edited by an implementing slice; the gate-local copy of `buildSanitizedEnv` was DELETED in the SAME slice that introduced the shared module, so NO surviving duplicate; NO counter was reported as 0 instead of NULL with a NAMED reason; NO slice wrote outside its own `files_to_change`; the step closed only after all five slices were `[DONE]`, each carrying a six-field summary and a measured ledger.
- **Tool-execution counts** — per slice: 136 (4 failed), 304 (5 failed), 132 (1 failed), 157 (9 failed) and 325 (3 failed). The THREE failed tool-execution outcomes attributed to `TR-S4-env-green` in `logs/slice-ledger/tool-executions.jsonl` (seq 16524 bucket other, seq 16587 bucket edit, seq 16719 bucket read, across 6 session keys) are SESSION tool-execution outcomes inside the dispatch window and NOT validation failures, because the slice's own `validation:` block reports 5 of 5 passed and failed 0.
- **Required-validation verdicts** — the FIVE DECLARED Step-04 commands, all GREEN with the four ambient `TURSO_*` variables cleared in the SAME invocation: 4 of 4 (2900 ms), 29 of 29 (3574 ms), 76 of 76 (2491 ms), 22 of 22 (2876 ms) and the plan-sync validator PASS with 0 errors and 0 warnings (143 ms) — 131 tests passed, 0 failed, 0 skipped, re-measured by this roll-up at THIS closure instant. The `FAIL undefined` line in the gate suite output is a STDOUT ARTEFACT of the gate child's own `writeReport` at `customization-utils.mjs:127` printing a report that carried no `name` — the suite itself passed 29 of 29.
- **Unavailable data** — the delivered context-token count is UNAVAILABLE for ALL SIXTEEN closed slices (`usage.token_usage.available: false`, `unavailable_reason: 'delivered_token_count_unavailable'`, `context_tokens_delivered: null`); an unavailable counter is NULL, NEVER 0, and EVERY NULL is named EXPLICITLY by a decision in its own summary. The layer-A OpenTelemetry leg is UNAVAILABLE for this step because `logs/telemetry/log.jsonl`, `logs/telemetry/metric.jsonl` and `logs/telemetry/trace.jsonl` are all 0 bytes, so `otel_state: 'NO-DATA'` while `measurement_state: 'MEASURED'`; `logs/telemetry/probe-attribution-sources.json` reports `llm_token_consumption` and `session_to_slice_binding` UNAVAILABLE. The RAG CONTEXT LEG was unavailable — `get_slice_context` for `TR-S4-env-green` returned `chunks: []`, `token_count: 0` and `dense_state: null` on BOTH the workflow and the gate server — so the PLAN-MANDATED fresh-process direct-read fallback was the authoritative route (Resolved decision 17). NO gate artefact exists for this slice in `artifacts/` (the only file there is `slice-P2-S6-1-live-response.json`, which belongs to another plan), and NO coverage percentage is reported because the `code-coverage` sub-gate ERRORS on the ABSENT git-ignored `coverage/coverage-exemptions.json` — a KNOWN tooling defect, NOT a slice gap.
- **Anomalies and open items** — the SETTINGS-VERSUS-CONTENT MISMATCH: `logs/telemetry/settings.json` reports `enabled: true` with the trace, metric and log signals all true and the `jsonl` exporter selected, yet all three signal files are 0 bytes, so the posture claims a collection that produced no record (the CONTENT leg is missing, not the configuration). The live MCP servers serve an EMPTY RAG context, so the fresh-process direct-read route stays authoritative until the final restart. The `slice-ledger` gate's `checked` count TRACKS the DONE set and RISES by one at every closure, so the `13` quoted by the earlier record is a SCOPE FACT and NOT a defect — the CURRENT count is 16.
- **Write set and gates** — TWO markdown trackers (the companion log and the plan) with NO production byte, NO test byte, NO dependency, NO new Jest project and NO generated-doc byte; each of the four focused suites ran ONCE and no broad suite, no coverage matrix, no build and no lint were run by the roll-up. The ONE consolidated `slice-advancement` gate, the `slice-ledger` gate, `stale-wip-plans`, `convergence-tracker` and `validate-plan-sync` were the only gates invoked and the four sub-gates were NEVER run individually. The `telemetry_ledger:` block was produced by the SANCTIONED WRITER `scripts/telemetry/write-slice-ledger.mjs`, which appended it at EOF, inspected 19 dispatch-record residue records with 0 removed and 19 kept, and removed its own transient dispatch record `logs/slice-ledger/dispatch/telemetry-repair__TR-S4-env-green.json`.
- **Byte and line accounting** — BEFORE: the companion log measured 185501 bytes and 1800 lines, measured immediately before this closure's tracker writes and BEFORE the sanctioned writer appended the sixteenth `telemetry_ledger:` block. AFTER: the companion log measures 204487 bytes and 1930 lines, measured immediately after this section was written and re-measured after this accounting line was itself edited in. The FINAL measurement is ALSO carried in the plan's `TR-S4-env-green` closure entry and in the RAG refresh evidence.
- **Next boundary** — the packet's `next_step` is 5, and the OPEN hot spots are the empty RAG context leg and the absent coverage-exemptions file, both carried forward as OWNED items rather than re-measured here; the fresh-process direct-read route stays authoritative under Resolved decision 17.

### Step 05 - R8 the two reindex hooks, R9 the index surface, R10 the paused-tracker headings and the wave closure

- **Status and goal** — status `[DONE]`, goal `implementing`, mode `fresh-session`, `tdd_sequence: green-only`, `next_step: 3`, five slices, 11 h. Each of the five slices (`TR-S4-env-hook-reindex`, `TR-S4-env-hook-freshness`, `TR-S4-surface`, `TR-S4-neatracing-headings`, `TR-S4-activation-green`) carries a six-field `slice_summary:` block in the `## Slice summaries` section above AND a MEASURED `telemetry_ledger:` block in the `## Appended telemetry ledger blocks` section below, so the `slice-ledger` gate now verifies `checked: 21` with `pass: true` and `vacuous: false`. PHASE 2 IS NOT CLOSED BY THIS STEP: Step 03 (the compaction lane) is still `[PLANNED]` and BLOCKED pending the user commit, so `TR-S3-compact` stays `[PLANNED]`, `scripts/telemetry/log-compaction.mjs` still does not exist, and `plans/telemetry-repair.plans.md` remains the ONE active `[WIP]` lane in `plans/`.
- **Objective** — close the activation wave (AC-05). R8's reach is FINISHED: the two reindex hooks were the LAST of the EIGHT NAMED SPAWN SITES IN FIVE FILES, so no child of the gate, the facade, the shell-free helper or either hook can receive the ambient `TURSO_*` family. R9's index surface names the live shape — 2 phases, 5 steps, 23 slices and 60 h — with the live status tokens and the live active-slice family. R10's paused NeatRacing tracker reads as paused in its HEADINGS as well as in its packet statuses.
- **Slices and criteria** — `TR-S4-env-hook-reindex` (AC-05A, the post-write hook's child inherits the shared sanitized environment, 2 h, 110 tool executions with 3 failed); `TR-S4-env-hook-freshness` (AC-05B, all four spawn sites of the pre-dispatch hook inherit the shared sanitized environment, 2 h, 208 with 4 failed); `TR-S4-surface` (AC-05C, the plan index and the roadmap name the live shape with the live tokens, 2 h, 175 with 5 failed); `TR-S4-neatracing-headings` (AC-05D, the paused NeatRacing tracker reads as paused in its headings, 2 h, 402 with 5 failed); `TR-S4-activation-green` (AC-05E, this wave roll-up — the activation is VERIFIED, NOT MERELY APPLIED, 3 h, 139 with 3 failed). The TEN ACTIVATION SLICES of the wave are `TR-S4-env-red`, `TR-S4-env-mcp`, `TR-S4-env-facade`, `TR-S4-env-helper`, `TR-S4-env-green`, `TR-S4-env-hook-reindex`, `TR-S4-env-hook-freshness`, `TR-S4-surface`, `TR-S4-neatracing-headings` and `TR-S4-activation-green` — ALL TEN NOW CARRY A SIX-FIELD SUMMARY.
- **Re-read evidence** — `scripts/agent-customization/hooks/post-write-reindex-hook.mjs:34` IMPORTS `buildSanitizedEnv` FROM `../mcp-env.mjs` AND ITS CHILD AT `:149` RECEIVES `env: buildSanitizedEnv()`; `scripts/agent-customization/hooks/pre-dispatch-freshness-hook.mjs:53` IMPORTS THE SAME SHARED BUILDER and ALL FOUR OF ITS SPAWN SITES — `:186`, `:204`, `:250` AND `:264` — RECEIVE `env: buildSanitizedEnv()`. NO HOOK DEFINES A SECOND COPY OF THE BUILDER, so the EIGHT-SITE REACH IS CLOSED WITH NO DUPLICATE LEFT BEHIND. `plans/README.md:7` AND `plans/Roadmap.md:26` NAME THE LIVE SHAPE AND THE LIVE BOUNDARY after the Step-05 flip, and BOTH SURFACES WERE ADVANCED TWICE BY THIS CLOSURE — the first advance named `TR-S4-activation-green` as the active slice while it was still `[WIP]`, and the second advance (after the flip) names Step 05 as `[DONE]` with all five of its slices closed and names the live boundary as the BLOCKED `TR-S3-compact` LANE in Step 03; the trigger-phrase lines at `plans/README.md:5`, `plans/README.md:18` and `plans/Roadmap.md:32` were left untouched by both advances. `plans/neatracing-voxel-racer.plans.md:266` CARRIES THE BARE `PLANNED` TOKEN ON THE PHASE 5 HEADING AND `:387` CARRIES IT ON THE STEP 30 HEADING, so the PHASE_PATTERN and the STEP_PATTERN in `mcp-plan-utils.mjs` READ THE PAUSED LANE AS PAUSED, and `plans/neatracing-voxel-racer.logs.md` WAS NOT TOUCHED BY THIS CLOSURE.
- **Stop conditions** — NEITHER reindex hook spawns a child without the shared builder's environment; the plan index and the roadmap carried NO stale shape, NO stale status token and NO stale active-slice pointer after this closure's two advances; the paused NeatRacing tracker advertises NO active phase and NO active step; NO slice wrote outside its own write set; NO counter was reported as 0 instead of NULL with a NAMED reason; the step closed only after all five slices were `[DONE]`, each carrying a six-field summary and a measured ledger.
- **Tool-execution counts** — the five Step-05 slices together carry 1034 tool executions with 20 failed, all of them observation-window outcomes rather than validation failures. The THREE failed tool-execution outcomes attributed to `TR-S4-activation-green` in `logs/slice-ledger/tool-executions.jsonl` are SESSION tool-execution outcomes inside the slice's observation window and NOT validation failures, because the slice's own `validation:` block reports 4 of 4 passed and failed 0.
- **Required-validation verdicts** — the FOUR DECLARED Step-05 commands, all GREEN **MEASURED BY THIS CLOSURE AND NOT INHERITED**, with all FOUR ambient `TURSO_*` variables cleared in the SAME invocation: `post-write-reindex-hook.test.mjs` 19 of 19 passed, exit 0; `pre-dispatch-freshness-hook.test.mjs` 47 of 47 passed, exit 0; `mcp-env.test.mjs` 4 of 4 passed, exit 0; and `validate-plan-sync.mjs` PASS with 0 errors and 0 warnings, exit 0 — 70 TESTS PASSED, 0 FAILED, 0 SKIPPED. THE PER-COMMAND DURATIONS ARE NOT AVAILABLE (the delegated runner reported the exit code, the suite and test counts and the verdict text but did NOT capture the per-command wall-clock figures), so EVERY `duration_ms` in the `validation:` results is NULL with the reason named in the slice's own decisions, and an unavailable counter is NULL, NEVER 0.
- **Unavailable data** — the delivered context-token count IS AVAILABLE for THIS slice: the dispatch record carried `context_tokens_delivered` as the NUMBER 4874, so `usage.token_usage.available: true` with `unavailable_reason: null`, while the prompt, completion and total token sub-counters stay NULL and are NEVER reported as 0. The layer-A OpenTelemetry leg remains UNAVAILABLE because the three signal files are 0 bytes, so `otel_state: 'NO-DATA'` while `measurement_state: 'MEASURED'`; the live RAG CONTEXT leg is UNAVAILABLE — `get_slice_context` for `TR-S4-activation-green` returned `chunks: []`, `token_count: 0`, `dense_state: null` and `usage.available: false` with `unavailable_reason: 'delivered_token_count_unavailable'` — so the PLAN-MANDATED fresh-process route was the authoritative measurement (Resolved decision 17). NO gate artefact exists for this slice in `artifacts/` (the only file there is `slice-P2-S6-1-live-response.json`, which belongs to another plan), and NO coverage percentage is reported because the `code-coverage` sub-gate ERRORS on the ABSENT git-ignored `coverage/coverage-exemptions.json` — a KNOWN tooling defect, NOT a slice gap.
- **Anomalies and open items** — the SETTINGS-VERSUS-CONTENT MISMATCH (the telemetry layer reports enabled with all three signals true while all three signal files are 0 bytes). The AC-05B CRITERION TEXT CITES THE FOUR PRE-DISPATCH SPAWN SITES AT LINES 156, 173, 210 AND 219 WHILE THE LIVE FILE CARRIES THEM AT 186, 204, 250 AND 264 — the sites are present and correct and the hook's own 47-test suite proves all four, so the drift is in the criterion's line cite and NOT in the behaviour. The live MCP servers still serve an EMPTY RAG context, so the fresh-process direct-read route stays authoritative until the final restart. The `slice-ledger` gate's `checked` count TRACKS the DONE set and RISES by one at every closure, so the `16` quoted by the Step-04 record is a SCOPE FACT and NOT a defect — the CURRENT count is 21.
- **Write set and gates** — TWO markdown trackers (the companion log and the plan) PLUS the two registration surfaces `plans/README.md` and `plans/Roadmap.md`, with NO production byte, NO test byte, NO dependency, NO new Jest project and NO generated-doc byte; each of the four focused suites ran ONCE and no broad suite, no coverage matrix, no build and no lint were run by the roll-up. The ONE consolidated `slice-advancement` gate, the `slice-ledger` gate, `stale-wip-plans`, `convergence-tracker` and `validate-plan-sync` were the only gates invoked and the four sub-gates were NEVER run individually. The `telemetry_ledger:` block was produced by the SANCTIONED WRITER `scripts/telemetry/write-slice-ledger.mjs`, which appended it at EOF, inspected 14 dispatch-record residue records with 0 removed and 14 kept, and removed its own transient dispatch record `logs/slice-ledger/dispatch/telemetry-repair__TR-S4-activation-green.json`; the RAG window was measured TWICE by the SAME fresh-process route and REPRODUCED EXACTLY (4874 = 2454 + 2420) rather than being measured once and trusted.
- **Byte and line accounting** — BEFORE: the companion log measured 262601 bytes and 2282 lines, measured immediately AFTER the sanctioned writer appended the twenty-first `telemetry_ledger:` block and AFTER the twenty-first `slice_summary:` block was written, and BEFORE this Step-05 compression record was written. AFTER: the companion log measures 275709 bytes and 2300 lines, measured immediately after this section was written and re-measured after this accounting line was itself edited in. The FINAL measurement is ALSO carried in the plan's `TR-S4-activation-green` closure entry and in the RAG refresh evidence.
- **Next boundary** — the `next_step` pointer NAMES STEP 03 because Step 03 is the only remaining open step of the plan and it is PARKED AND BLOCKED; the pointer names the LIVE BOUNDARY and does NOT imply that Step 03 is dispatchable. The compaction lane was re-measured and is still BLOCKED: `git diff --numstat` over `plans/neatracing-voxel-racer.logs.md` reports 315 INSERTIONS AND 0 DELETIONS at this closure (measured here and NOT TRUSTED AS A CARRIED-FORWARD CONSTANT), and `scripts/telemetry/log-compaction.mjs` and `scripts/telemetry/log-compaction.test.mjs` still do not exist, so `AC-03B`'s REFUSAL PATH WOULD FIRE and the slice cannot dispatch. The COMMIT IS A USER ACTION and NO MUTATING GIT COMMAND WAS RUN BY THIS CLOSURE. The OPEN hot spots are the empty RAG context leg, the absent coverage-exemptions file and the parked compaction lane, all three carried forward as OWNED items rather than re-measured here.

### Step 06 - R11 the duration-base stability contract - the first heartbeat owns the monotonic base

- **Status and goal** — status `[DONE]`, goal `implementing`, mode `fresh-session`, `tdd_sequence: red-green`, `next_step: 3`, three slices, 8 h. The packet was worked in dependency order — RED, PRODUCER, GREEN — and NO SLICE STARTED WHILE ITS DEPENDENCIES WERE NOT `[DONE]`. Each of the three slices (`TR-S6-duration-red`, `TR-S6-duration-producer`, `TR-S6-duration-green`) carries a six-field `slice_summary:` block in the `## Slice summaries` section above AND a MEASURED `telemetry_ledger:` block in the `## Appended telemetry ledger blocks` section below — the 22nd, 23rd and 24th pairs — so the `slice-ledger` gate verifies `checked: 24` with `pass: true` and `vacuous: false`. PHASE 2 IS NOT CLOSED BY THIS STEP: Step 03 (the compaction lane) is still `[PLANNED]` and BLOCKED pending the user commit, so `TR-S3-compact` stays `[PLANNED]`, `scripts/telemetry/log-compaction.mjs` still does not exist, and `plans/telemetry-repair.plans.md` remains the ONE active `[WIP]` lane in `plans/`. THIS STEP LEAVES THE PLAN WITH ZERO `[WIP]` STEPS AND ZERO `[WIP]` SLICES — THE LEGAL POSTURE, BECAUSE `mcp-plan-utils.mjs:125-130` DEMANDS **AT MOST ONE** `[WIP]` STEP IN A PHASE.
- **Objective** — close R11 ON THE ORIGINAL DEFECT ONLY (AC-06): the FIRST `started_monotonic_ns` of a slice identity survives every producer heartbeat, so the measured window starts at the FIRST dispatch and not at the LAST heartbeat, while `dispatch_seq` and `context_tokens_delivered` are refreshed from every heartbeat and a caller-supplied base is still honoured verbatim. THE HELPER `scripts/telemetry/telemetry-contract.mjs`, THE WRITER, THE FIVE-FIELD `DISPATCH_RECORD_FIELDS` CONTRACT AND THE WRITER's MEASUREMENT PATH ARE UNCHANGED, AND THERE IS NO CURRENCY GUARD, NO `stale_dispatch_base` TOKEN, NO NEW TEST FILE AND NO POST-RESTART LIVE-ACCEPTANCE SLICE — THOSE SCOPES WERE WITHDRAWN BY THE 2026-12-01 NARROWING PATCH, NOT DEFERRED.
- **Slices and criteria** — `TR-S6-duration-red` (`red-testing`, write set the EXISTING producer suite `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs`, 2 h): THE RED CONTRACT WAS MEASURED RED BY ASSERTION INSIDE THE PRODUCER's OWN SUITE — the two contract cases failed while the nineteen pre-existing cases stayed green, so the run failed for the missing implementation and not for a setup, syntax or module-resolution error, which discharges the step's own red stop condition; its pair is the 22nd (`slice_summary:` AT `:1192` AND THE 22nd `telemetry_ledger:` BLOCK). `TR-S6-duration-producer` (`implementing`, write set the single production file `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`, 3 h): THE PRODUCER READS THE BASE ALREADY ON DISK FOR THAT SLICE IDENTITY AND PASSES IT THROUGH, so the first base survives while the heartbeat signals still refresh, and THE HELPER STAYED BYTE-UNCHANGED; its pair is the 23rd (`slice_summary:` AT `:1235` AND THE 23rd `telemetry_ledger:` BLOCK) and its `outcome` WAS PROMOTED IN PLACE TO `pass` BY THE GREEN CLOSURE. `TR-S6-duration-green` (`green-testing`, write set the four tracker files, 3 h): ALL FOUR DECLARED Step-06 COMMANDS RAN GREEN IN ONE LANE, and the same two cases that were red are now green inside the producer's own suite, so the fix is proven WITHOUT ANY EDIT TO THE RED CONTRACT FILE; its pair is the 24th (`slice_summary:` AT `:1254` AND THE 24th `telemetry_ledger:` BLOCK).
- **Stop conditions** — no heartbeat re-stamped `started_monotonic_ns` instead of preserving it and no heartbeat froze `dispatch_seq` or `context_tokens_delivered` instead of refreshing them, both proven by the SAME two cases turning green; THE HELPER WAS NOT MODIFIED, MOVED OR RE-DESIGNED and its re-stamp fallback survives as the first-dispatch path; the producer's five-field payload contract did not change and the writer's measurement path did not change; the red run failed by assertion and not by a syntax error, a bad fixture or an uncaught module-resolution error; no slice wrote outside its own write set; AND THE COMPACTION LANE `TR-S3-compact` IN Step 03 STAYED `[PLANNED]` AND BLOCKED WHILE THE STEP RAN.
- **Tool-execution counts** — the failed tool-execution outcomes inside the three slices' observation windows are SESSION outcomes and NOT validation failures, because each slice's own `validation:` block reports its own counts. This record POINTS AT the three existing pairs — the 22nd, 23rd and 24th `telemetry_ledger:` blocks — instead of restating their counters.
- **Required-validation verdicts** — the FOUR declared Step-06 commands, all GREEN and measured in one lane with all four ambient `TURSO_*` variables cleared in the SAME invocation: the producer's own direct suite 21 of 21, the untouched-helper guard 71 of 71, the consumer guard 43 of 43 and the plan-sync validator PASS with 0 errors and 0 warnings — 135 TESTS PASSED, 0 FAILED, 0 SKIPPED. The per-command figures are in the 24th `telemetry_ledger:` block and are NOT RESTATED HERE, and NO SUITE WAS RE-RUN AS A SUBSTITUTE FOR THE POST-RESTART VERIFICATION that is now the live boundary.
- **Unavailable data** — the delivered context-token count is UNAVAILABLE for the two later slices (`usage.token_usage.available: false` with `unavailable_reason: 'delivered_token_count_unavailable'`), so `context_tokens` and `usage.token_usage.total_tokens` are NULL and NEVER 0. The layer-A OpenTelemetry leg is UNAVAILABLE because the three signal files are 0 bytes, so `otel_state: 'NO-DATA'` while `measurement_state: 'MEASURED'`; the live MCP/RAG context leg is UNAVAILABLE until the owed restart, so the PLAN-MANDATED fresh-process route stayed the authoritative measurement; and NO coverage percentage is reported because the `code-coverage` sub-gate ERRORS on the absent git-ignored `coverage/coverage-exemptions.json` — a KNOWN tooling defect, NOT a step gap.
- **Anomalies and open items** — the SETTINGS-VERSUS-CONTENT MISMATCH (the telemetry layer reports enabled with all three signals true while all three signal files are 0 bytes). The KNOWN TOOL-EXECUTION MIS-ATTRIBUTION (four `exec` rows attributed to `B3-impl` at sequence 20374), which is why the verification lane must check attribution directly. THE THREE `duration_ms` FIGURES ARE NOT A BEFORE/AFTER TRIPLE — the red slice's window is last-re-stamp-scoped, the producer's is preserved-base-scoped and the green slice's is first-dispatch-scoped — so they did not measure the same window and are NOT comparable. The AMBIENT `TURSO_*` CONTAMINATION OF THE MEASURING SHELL is an ENVIRONMENT fact and not a step regression, because every counted measurement cleared all four variables in the SAME invocation.
- **Write set and gates** — ONE production file, ONE existing test file and FOUR tracker files — NO new test file, NO dependency, NO new Jest project and NO generated-doc byte; the four focused suites ran ONCE each and no broad suite, no coverage matrix, no build and no lint were run. The `telemetry_ledger:` blocks were produced by the SANCTIONED WRITER.
- **Byte and line accounting** — BEFORE: the companion log measured 297352 bytes and 2729 lines, measured immediately BEFORE this Step-06 compression record was written. AFTER: the companion log measures 306873 bytes and 2749 lines, measured immediately after this section was written and re-measured after this accounting line was itself edited in.
- **Next boundary** — THE NEXT BOUNDARY IS A VERIFICATION BOUNDARY, NOT A SLICE: ONE CLI/VS Code RESTART so the MCP servers respawn fresh, then four independent checks — the live MCP/RAG context is no longer empty, the true first-dispatch duration survives across heartbeats, the delivered-token count is available or its explicit reasons are named with every unavailable counter NULL and never 0, and tool-execution attribution is correct. The packet's `next_step` is 3, and Step 03 is still parked and blocked and NOT dispatchable. The OPEN hot spots are the empty RAG context leg, the absent coverage-exemptions file and the parked compaction lane, all three carried forward as OWNED items rather than re-measured here.

### Step 03 - R5 the required-settings baseline and R6 the log compaction

- **Status and goal** — status `[DONE]`, goal `implementing`, mode `fresh-session`, `tdd_sequence: green-only`, `next_step: 3`, three slices, 11 h. The packet was worked in dependency order — the settings baseline, then the compaction tool, then the green closure — and NO SLICE STARTED WHILE ITS DEPENDENCIES WERE NOT `[DONE]`. Each of the three slices (`TR-S3-settings`, `TR-S3-compact`, `TR-S3-green`) carries a six-field `slice_summary:` block in the `## Slice summaries` section above and a `telemetry_ledger:` block in the appended region at the END of this file — the 11th, the 29th and the 30th pairs. NOTHING WAS DELETED FROM THE PLAN: the Step-03 step packet, its objective, its stop conditions, its two required validations and its three slice packets remain VERBATIM in `plans/telemetry-repair.plans.md`, so this is the LOG-SIDE compression record and NOT a replacement for the plan's own step record. THIS STEP IS THE STEP THAT COMPACTS THE OTHER TRACKER's LOG — `plans/neatracing-voxel-racer.logs.md` WAS REWRITTEN IN FULL BY THE SANCTIONED TOOL AND NOW CARRIES ITS OWN `## Slice summaries` SECTION WITH SIX SIX-FIELD SUMMARIES, WHICH IS THE FIRST ADOPTION OF THE CONTRACT OUTSIDE THIS PLAN.
- **Objective** — close R5 (THE REQUIRED-SETTINGS BASELINE IS TRACKED AND ENFORCEABLE) and R6 (THE NeatRACING LOG IS COMPACTED INTO ONE SIX-FIELD SUMMARY PER SLICE, WITH NO RAW ARCHIVE AND NO DIGEST COLUMN, AND THE PAUSED LANE STAYS RESUMABLE) — AC-03A, AC-03B and AC-03C.
- **Slices and criteria** — `TR-S3-settings` (`implementing`, write set four files — the validator, its suite, the tracked baseline and `.vscode/settings.json`, 4 h): THE TRACKED BASELINE DECLARES THE REQUIRED VS CODE SETTINGS AND THE VALIDATOR COMPARES THE LOCAL SETTINGS AGAINST IT AND RECONCILES IT IN APPLY MODE, AND THE REAL LOCAL SETTINGS FILE IS CHECKED WITHOUT BEING WRITTEN; its pair is the 11th (`slice_summary:` AT `:705` AND THE 11th `telemetry_ledger:` BLOCK) AND ITS `outcome` IS `pass`. `TR-S3-compact` (`implementing`, write set the tool, its suite and the racer log, 4 h): THE TOOL AND ITS TEST ALREADY EXISTED AS UNTRACKED FILES, SO THIS SLICE EDITED THEM — THE F5 DOCBLOCK CORRECTION AND THE LOAD-BEARING ESM-FLAG REQUIREMENT, WITH NO BEHAVIOURAL ASSERTION CHANGED — AND THE RED-THEN-GREEN PROOF WAS RECONSTRUCTED BY REPLAY (RESOLVED DECISION #30); its pair is the 29th (`slice_summary:` AT `:1401` AND THE 29th `telemetry_ledger:` BLOCK) AND ITS `outcome` IS `pass`. `TR-S3-green` (`green-testing`, write set this log, the plan and the racer log, 3 h): THE GUARDED REAL COMPACTION RAN, BOTH DECLARED COMMANDS RAN GREEN IN ONE LANE, THE SIX RESOLVED SUMMARIES WERE WRITTEN, THE ACCOUNTING AND THE FOUR-CATEGORY REVIEW WERE RECORDED AND THE PLAN WAS COMPRESSED FOR HANDOFF; its pair is the 30th (`slice_summary:` AT `:1423` AND THE 30th `telemetry_ledger:` BLOCK) AND ITS `outcome` IS `pass`.
- **Stop conditions** — THE COMPACTION RAN ONLY OVER A REGION WITH ZERO UNCOMMITTED LINES, RE-MEASURED AT THE MOMENT OF USE AGAINST HEAD `7f22d220 step-06`, AND THE TOOL's OWN REFUSAL PATH NEVER FIRED. NO SLICE WROTE A PRODUCTION FILE ANOTHER SLICE OWNS (THE RACER LOG IS NAMED BY BOTH THE COMPACTION SLICE AND THE GREEN SLICE, AND THE GREEN SLICE's OWN WRITE IS THE SIX SUMMARIES IN THAT FILE), AND THE ONE CROSS-SLICE TRACKER WRITE IS DISCLOSED HERE RATHER THAN DENIED: THE `TR-S3-compact` F5 ACT WROTE `plans/telemetry-repair.plans.md` — A FILE NAMED IN `TR-S3-green`'s OWN `files_to_change` AND NOT IN `TR-S3-compact`'s — TO RECORD ITS OWN F5 DISCHARGE; IT WAS A TRACKER-SIDE DISCLOSURE WRITE, IT CHANGED NO PRODUCTION BYTE, AND IT IS DISCLOSED AS A WRITE-SET DEVIATION IN THE `TR-S3-green` CLOSURE ENTRY OF `plans/telemetry-repair.plans.md` (RESOLVED DECISION #31). THE TEN DANGLING POINTERS WERE DISCLOSED AND NOT RE-POINTED; NO UNAVAILABLE COUNTER WAS REPORTED AS 0 IN ANY OF THE SIX RACER SUMMARIES; AND THE COMPACTED LOG KEPT EVERY PAUSED-STEP BOUNDARY RECOVERABLE, so the racer lane can still be resumed from the compacted log alone.
- **Tool-execution counts** — across the 30 `telemetry_ledger:` blocks of this plan, `logs/slice-ledger/tool-executions.jsonl` records `outcome: failed` for 532 OF THE 25 218 EXECUTION ROWS — SESSION OUTCOMES AND NOT VALIDATION FAILURES, and the ledger's own `validation` block is the AUTHORITATIVE FAILURE COUNT.
- **Required-validation verdicts** — the TWO declared Step-03 commands, both GREEN and measured in ONE lane: the required-settings baseline suite `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs` at 38 of 38 and the compaction-tool suite `npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs` at 12 of 12 — 50 TESTS PASSED, 0 FAILED, 0 SKIPPED. The per-command figures are in the 29th and the 30th `telemetry_ledger:` blocks and are NOT RESTATED HERE, and NO BROAD SUITE, NO COVERAGE MATRIX, NO BUILD AND NO LINT WERE RUN. `validation.failed` SUMS TO 2 across the 30 blocks and BOTH BELONG TO `TR-S6-duration-red` — A RED-TESTING SLICE WHOSE DELIVERABLE IS THE RED CONTRACT ITSELF (2 FAILED / 19 PASSED / 21 TOTAL, EXIT 1, BOTH FAILURES BEING ASSERTIONS INSIDE THE NEW RED-CONTRACT BLOCK), so a red slice's own failures are the deliverable and not a closure defect; EVERY OTHER BLOCK READS `failed: 0`, AND THE STEP-03 PAIR READS 2 TOTAL / 2 PASSED / 0 FAILED / 0 SKIPPED EACH. NO `artifacts/` GATE ARTEFACT REPORTED A FAILING GATE FOR THIS STEP.
- **Unavailable data** — `measurement_state` IS `MEASURED` IN ALL 30 BLOCKS; `otel_state` IS `NO-DATA` IN ALL 30 BECAUSE `logs/telemetry/log.jsonl`, `logs/telemetry/metric.jsonl` AND `logs/telemetry/trace.jsonl` ARE ALL 0 BYTES WHILE `logs/telemetry/settings.json` REPORTS `enabled: true` WITH ALL THREE SIGNALS TRUE — SO THE LAYER-A LEG IS UNAVAILABLE AND THE REPO-OWNED LAYER-B MEASUREMENT CARRIES THE NUMBERS. THE DELIVERED-TOKEN COUNTER IS UNAVAILABLE IN 23 OF THE 30 BLOCKS (`usage.token_usage.available: false` WITH `unavailable_reason: delivered_token_count_unavailable`) AND IS A MEASURED NUMBER IN 7, AND AN UNAVAILABLE COUNTER IS NULL AND NEVER 0; `usage.tool_executions` IS AVAILABLE IN ALL 30 BLOCKS WITH NO UNREPORTED REASON; THE SIX RACER SUMMARIES CARRY `null` FOR EVERY COUNTER THAT THE RACER LANE NEVER MEASURED AND NAME EACH ONE IN ITS OWN `decisions`; AND NO COVERAGE PERCENTAGE IS REPORTED FOR THIS STEP BECAUSE NO `src/` BYTE AND NO `scripts/agent-customization/` BYTE CHANGED.
- **Anomalies and open items** — the SETTINGS-VERSUS-CONTENT MISMATCH (the telemetry layer reports enabled with all three signals true while all three signal files are 0 bytes). THE TWO STEP-03 LEDGER BLOCKS ARE THE LONGEST WINDOWS IN THE PLAN BY AN ORDER OF MAGNITUDE (`duration_ms` 31 080 302 FOR `TR-S3-compact` AND 1 096 389 FOR `TR-S3-green` AGAINST A 62 029 978 ms TOTAL ACROSS ALL 30 BLOCKS), WHICH IS THE COMPACTION LANE's OWN COST AND NOT A DEFECT. THE COMPACTED RACER LOG NOW CARRIES 46 350 NET DELETED LINES AGAINST HEAD `7f22d220 step-06` AND IS THEREFORE A DIRTY REGION, SO THE COMPACTION TOOL's OWN REFUSAL PATH WOULD FIRE ON A SECOND RUN OVER IT. `scripts/telemetry/log-compaction.mjs` AND `scripts/telemetry/log-compaction.test.mjs` ARE STILL UNTRACKED BECAUSE NO MUTATING GIT COMMAND IS AUTHORIZED IN THIS LANE. AND THE RAG INDEX IS STALE FOR EVERY TRACKER WRITE IN THIS STEP, WHICH IS AN OWED ITEM AND NOT A DEFECT.
- **Write set and gates** — THE STEP's WRITE SET WAS THE TOOL, ITS SUITE AND THREE TRACKER FILES — NO NEW TEST FILE, NO DEPENDENCY, NO NEW JEST PROJECT AND NO GENERATED-DOC BYTE; BOTH FOCUSED SUITES RAN ONCE EACH and NO BROAD SUITE, NO COVERAGE MATRIX, NO BUILD AND NO LINT WERE RUN. THE BUCKET MIX OF THE LIVE OBSERVATION LEDGER IS read 6 874, search 6 422, exec 6 413, other 2 983 AND edit 2 526 OVER 25 218 ROWS, SO THE EDIT SHARE IS THE SMALLEST, WHICH MATCHES A STEP THAT SPENDS ITS BUDGET ON READING AND MEASURING. THE COMPACTION CUT THE TARGET LOG FROM 11 635 036 TO 12 523 BYTES — A 99.89 PER CENT REDUCTION — SO THE NEXT LANE READS A 12 KB FILE INSTEAD OF AN 11.6 MB ONE.
- **Byte and line accounting** — BEFORE: the companion log measured 372987 bytes and 3332 LF-TERMINATED PHYSICAL LINES, measured immediately BEFORE this Step-03 compression record was written. AFTER: the companion log measures 383697 bytes and 3351 LF-TERMINATED PHYSICAL LINES, measured immediately after this section was written and re-measured after this accounting line was itself edited in. The FINAL measurement is ALSO carried in the plan's `TR-S3-green` closure entry.
- **Next boundary** — THE COMPACTED RACER LOG IS THE OTHER HALF OF THE RECOVERY: ITS SIX SUMMARIES CARRY THE PAUSED-STEP BOUNDARIES (STEP 30, STEP 30A, STEP 31, STEP 32 AND THE `P5-S30-repin` MARKER) AND THE `green_light: NOT GRANTED` VERDICT, SO THE RACER LANE CAN BE RESUMED FROM THAT FILE ALONE. The OPEN HOT SPOTS ARE THE OWED RAG REFRESH, THE UNTRACKED TOOL AND THE TEN DANGLING POINTERS, ALL THREE CARRIED FORWARD AS OWNED ITEMS RATHER THAN RE-MEASURED HERE.

## Appended telemetry ledger blocks

**All 30 measured blocks live in this section, in closure order.** They are the machine-written output of `scripts/telemetry/write-slice-ledger.mjs` and are reproduced here **byte-for-byte** (SHA-256 verified against the pre-compaction file) ${EM} they are never hand-authored. **A counter recorded as `null` was unavailable at measurement time and is not the same as `0`.**

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S1-db'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 1289253
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8302576
    rss_bytes: 59473920
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 1697
      completed_executions: 1672
      failed_executions: 25
      sessions_observed: 35
      breakdown:
        edit: 86
        exec: 393
        other: 243
        read: 515
        search: 460
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts'
        status: 'passed'
        duration_ms: 10041
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: 2334
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs'
        status: 'passed'
        duration_ms: 2315
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S1-gate'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 210055
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 6994800
    rss_bytes: 59031552
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 600
      completed_executions: 593
      failed_executions: 7
      sessions_observed: 12
      breakdown:
        edit: 29
        exec: 126
        other: 77
        read: 182
        search: 186
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts'
        status: 'passed'
        duration_ms: 9958
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S1-config'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 172744
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7058792
    rss_bytes: 58478592
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 181
      completed_executions: 177
      failed_executions: 4
      sessions_observed: 6
      breakdown:
        edit: 15
        exec: 46
        other: 36
        read: 44
        search: 40
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S1-lane'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 160395
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7178480
    rss_bytes: 58929152
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 418
      completed_executions: 412
      failed_executions: 6
      sessions_observed: 8
      breakdown:
        edit: 43
        exec: 86
        other: 49
        read: 130
        search: 110
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S1-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 393709
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7343072
    rss_bytes: 58920960
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 160
      completed_executions: 157
      failed_executions: 3
      sessions_observed: 4
      breakdown:
        edit: 13
        exec: 28
        other: 18
        read: 45
        search: 56
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:base -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.test.ts'
        status: 'passed'
        duration_ms: 10751
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs'
        status: 'passed'
        duration_ms: 2643
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: 2514
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S2-measure'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 143770
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7600200
    rss_bytes: 55824384
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 1201
      completed_executions: 1187
      failed_executions: 14
      sessions_observed: 36
      breakdown:
        edit: 27
        exec: 506
        other: 78
        read: 338
        search: 252
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'node --test scripts/agent-customization/mcp/__tests__/mcp.red.test.mjs'
        status: 'passed'
        duration_ms: 196
      - name: 'npm run jest:base -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.test.ts'
        status: 'passed'
        duration_ms: 15500
      - name: 'npm run jest:base -- --runTestsByPath src/observability/telemetry/telemetry.exporter.test.ts'
        status: 'passed'
        duration_ms: 4900
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs'
        status: 'passed'
        duration_ms: 2500
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S2-models'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 150210
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7743552
    rss_bytes: 56442880
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 597
      completed_executions: 589
      failed_executions: 8
      sessions_observed: 17
      breakdown:
        edit: 50
        exec: 112
        other: 84
        read: 157
        search: 194
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'node scripts/agent-customization/validate-agent-frontmatter.mjs --json --strict'
        status: 'passed'
        duration_ms: null
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-agent-frontmatter.test.mjs'
        status: 'passed'
        duration_ms: 2807
      - name: 'node scripts/agent-customization/validate-skill-frontmatter.mjs --json --strict'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S2-ledger'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 157092
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7883128
    rss_bytes: 57147392
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 553
      completed_executions: 546
      failed_executions: 7
      sessions_observed: 11
      breakdown:
        edit: 62
        exec: 101
        other: 81
        read: 169
        search: 140
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs'
        status: 'passed'
        duration_ms: 4329
      - name: 'node scripts/agent-customization/gates/slice-ledger.gate.mjs --plan=plans/telemetry-repair.plans.md --json'
        status: 'passed'
        duration_ms: 117
      - name: 'node scripts/agent-customization/validate-skill-frontmatter.mjs --json --strict'
        status: 'passed'
        duration_ms: 152
      - name: 'npm run agents:routing-table:gate'
        status: 'passed'
        duration_ms: 700
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S2-pointers'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 1193071
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7900384
    rss_bytes: 57171968
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 46
      completed_executions: 46
      failed_executions: 0
      sessions_observed: 2
      breakdown:
        edit: 8
        exec: 25
        other: 3
        read: 2
        search: 8
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'node scripts/agent-customization/gates/slice-advancement.gate.mjs --slice-id=TR-S2-pointers --changed-files=plans/neatracing-voxel-racer.plans.md --plan=plans/telemetry-repair.plans.md --json'
        status: 'passed'
        duration_ms: 2784
      - name: 'node scripts/agent-customization/gates/slice-ledger.gate.mjs --plan=plans/telemetry-repair.plans.md --json'
        status: 'passed'
        duration_ms: 105
      - name: 'node scripts/agent-customization/gates/stale-wip-plans.gate.mjs --json'
        status: 'passed'
        duration_ms: 103
      - name: 'node scripts/agent-customization/gates/convergence-tracker.gate.mjs --plan=plans/telemetry-repair.plans.md --slice-id=TR-S2-pointers --json'
        status: 'passed'
        duration_ms: 94
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S2-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 183733
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 7769000
    rss_bytes: 56717312
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 156
      completed_executions: 154
      failed_executions: 2
      sessions_observed: 4
      breakdown:
        edit: 13
        exec: 47
        other: 22
        read: 39
        search: 35
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'node --test scripts/agent-customization/mcp/__tests__/mcp.red.test.mjs'
        status: 'passed'
        duration_ms: 188
      - name: 'npm run jest:base -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.test.ts'
        status: 'passed'
        duration_ms: 17812
      - name: 'npm run jest:base -- --runTestsByPath src/observability/telemetry/telemetry.exporter.test.ts'
        status: 'passed'
        duration_ms: 4950
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/gates/slice-ledger.gate.test.mjs'
        status: 'passed'
        duration_ms: 4537
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S3-settings'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 451237
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8238744
    rss_bytes: 57651200
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 270
      completed_executions: 265
      failed_executions: 5
      sessions_observed: 7
      breakdown:
        edit: 21
        exec: 60
        other: 38
        read: 83
        search: 68
      unavailable_reason: null
  validation:
    total: 1
    passed: 1
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs'
        status: 'passed'
        duration_ms: 334
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-mcp'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 299029
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8242368
    rss_bytes: 56971264
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 304
      completed_executions: 299
      failed_executions: 5
      sessions_observed: 5
      breakdown:
        edit: 43
        exec: 121
        other: 26
        read: 74
        search: 40
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 405
      - name: 'scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs'
        status: 'passed'
        duration_ms: 1120
      - name: 'scripts/agent-customization/mcp/lazy-facade-core.test.mjs'
        status: 'passed'
        duration_ms: 363
      - name: 'scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs'
        status: 'passed'
        duration_ms: 579
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-red'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 150263
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8322360
    rss_bytes: 57327616
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 136
      completed_executions: 132
      failed_executions: 4
      sessions_observed: 5
      breakdown:
        edit: 21
        exec: 35
        other: 16
        read: 38
        search: 26
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 399
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/lazy-facade-core.test.mjs scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs'
        status: 'passed'
        duration_ms: 1676
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-facade'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 99691
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8540512
    rss_bytes: 57966592
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 132
      completed_executions: 131
      failed_executions: 1
      sessions_observed: 5
      breakdown:
        edit: 8
        exec: 34
        other: 24
        read: 42
        search: 24
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/lazy-facade-core.test.mjs'
        status: 'passed'
        duration_ms: 2728
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs'
        status: 'passed'
        duration_ms: 3975
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 88
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-helper'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 54317
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8598880
    rss_bytes: 58507264
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 157
      completed_executions: 148
      failed_executions: 9
      sessions_observed: 6
      breakdown:
        edit: 5
        exec: 44
        other: 21
        read: 41
        search: 46
      unavailable_reason: null
  validation:
    total: 3
    passed: 3
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs'
        status: 'passed'
        duration_ms: 3206
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs scripts/agent-customization/mcp/lazy-facade-core.test.mjs'
        status: 'passed'
        duration_ms: 3978
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 93
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 232028
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8642472
    rss_bytes: 58277888
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 325
      completed_executions: 322
      failed_executions: 3
      sessions_observed: 6
      breakdown:
        edit: 32
        exec: 124
        other: 37
        read: 68
        search: 64
      unavailable_reason: null
  validation:
    total: 5
    passed: 5
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 2900
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-gate-mcp.test.mjs'
        status: 'passed'
        duration_ms: 3574
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/lazy-facade-core.test.mjs'
        status: 'passed'
        duration_ms: 2491
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/mcp-utils.spawn.test.mjs'
        status: 'passed'
        duration_ms: 2876
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 143
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-hook-reindex'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 94075
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8772072
    rss_bytes: 58060800
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 110
      completed_executions: 110
      failed_executions: 0
      sessions_observed: 5
      breakdown:
        edit: 7
        exec: 37
        other: 22
        read: 29
        search: 15
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs'
        status: 'passed'
        duration_ms: 2646
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs'
        status: 'passed'
        duration_ms: 3699
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 2532
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 96
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-env-hook-freshness'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 134514
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8676472
    rss_bytes: 57815040
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 208
      completed_executions: 200
      failed_executions: 8
      sessions_observed: 5
      breakdown:
        edit: 18
        exec: 64
        other: 23
        read: 56
        search: 47
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs'
        status: 'passed'
        duration_ms: 2462
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs'
        status: 'passed'
        duration_ms: 4340
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 2676
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 109
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-surface'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 140320
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8689584
    rss_bytes: 58179584
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 175
      completed_executions: 174
      failed_executions: 1
      sessions_observed: 5
      breakdown:
        edit: 9
        exec: 58
        other: 25
        read: 49
        search: 34
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/post-write-reindex-hook.test.mjs'
        status: 'passed'
        duration_ms: 3802
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/hooks/pre-dispatch-freshness-hook.test.mjs'
        status: 'passed'
        duration_ms: 4844
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 2607
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 105
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-neatracing-headings'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 588395
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8830872
    rss_bytes: 58146816
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4984
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 402
      completed_executions: 397
      failed_executions: 5
      sessions_observed: 6
      breakdown:
        edit: 53
        exec: 87
        other: 41
        read: 111
        search: 110
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'post-write-reindex-hook.test.mjs'
        status: 'passed'
        duration_ms: 3023
      - name: 'pre-dispatch-freshness-hook.test.mjs'
        status: 'passed'
        duration_ms: 4004
      - name: 'mcp-env.test.mjs'
        status: 'passed'
        duration_ms: 2656
      - name: 'validate-plan-sync.mjs'
        status: 'passed'
        duration_ms: 126
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S4-activation-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 60918
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 8892400
    rss_bytes: 58126336
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4874
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 139
      completed_executions: 136
      failed_executions: 3
      sessions_observed: 5
      breakdown:
        edit: 4
        exec: 38
        other: 35
        read: 25
        search: 37
      unavailable_reason: null
  validation:
    total: 4
    passed: 4
    failed: 0
    skipped: 0
    results:
      - name: 'post-write-reindex-hook.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'pre-dispatch-freshness-hook.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'mcp-env.test.mjs'
        status: 'passed'
        duration_ms: null
      - name: 'validate-plan-sync.mjs'
        status: 'passed'
        duration_ms: null
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S6-duration-red'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 326871
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 9314160
    rss_bytes: 60497920
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 129
      completed_executions: 127
      failed_executions: 2
      sessions_observed: 5
      breakdown:
        edit: 3
        exec: 16
        other: 16
        read: 51
        search: 43
      unavailable_reason: null
  validation:
    total: 21
    passed: 19
    failed: 2
    skipped: 0
    results:
      - name: 'neataptic-workflow-mcp.direct.test.mjs'
        status: 'failed'
        duration_ms: 3203
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S6-duration-producer'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 387493
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 9302024
    rss_bytes: 60604416
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 213
      completed_executions: 211
      failed_executions: 2
      sessions_observed: 5
      breakdown:
        edit: 4
        exec: 63
        other: 16
        read: 72
        search: 58
      unavailable_reason: null
  validation:
    total: 111
    passed: 111
    failed: 0
    skipped: 0
    results:
      - name: 'neataptic-workflow-mcp.test.ts'
        status: 'passed'
        duration_ms: 26327
      - name: 'neataptic-workflow-mcp.direct.test.mjs'
        status: 'passed'
        duration_ms: 2585
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S6-duration-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 2512916
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 9674720
    rss_bytes: 63365120
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 691
      completed_executions: 681
      failed_executions: 10
      sessions_observed: 25
      breakdown:
        edit: 39
        exec: 179
        other: 111
        read: 197
        search: 165
      unavailable_reason: null
  validation:
    total: 135
    passed: 135
    failed: 0
    skipped: 0
    results:
      - name: 'neataptic-workflow-mcp.direct.test.mjs'
        status: 'passed'
        duration_ms: 2585
      - name: 'telemetry-contract.test.mjs'
        status: 'passed'
        duration_ms: 350
      - name: 'write-slice-ledger.test.mjs'
        status: 'passed'
        duration_ms: 4978
      - name: 'validate-plan-sync.mjs'
        status: 'passed'
        duration_ms: 110
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S7-corpus-diagnose'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 2406400
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 10010728
    rss_bytes: 62738432
  usage:
    token_usage:
      available: false
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: null
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: 'delivered_token_count_unavailable'
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 437
      completed_executions: 428
      failed_executions: 9
      sessions_observed: 9
      breakdown:
        edit: 22
        exec: 76
        other: 57
        read: 121
        search: 161
      unavailable_reason: null
  validation:
    total: 59
    passed: 59
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs'
        status: 'passed'
        duration_ms: 3470
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: 558
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 128
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S7-corpus-fix'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 4636020
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 10496896
    rss_bytes: 56954880
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4925
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 266
      completed_executions: 265
      failed_executions: 1
      sessions_observed: 10
      breakdown:
        edit: 8
        exec: 71
        other: 34
        read: 71
        search: 82
      unavailable_reason: null
  validation:
    total: 61
    passed: 61
    failed: 0
    skipped: 0
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S7-corpus-red'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 7614975
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 10561720
    rss_bytes: 59379712
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4922
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 225
      completed_executions: 222
      failed_executions: 3
      sessions_observed: 6
      breakdown:
        edit: 7
        exec: 43
        other: 29
        read: 68
        search: 78
      unavailable_reason: null
  validation:
    total: 61
    passed: 61
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs'
        status: 'passed'
        duration_ms: 3234
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: 587
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 123
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S7-corpus-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 5609793
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 10566248
    rss_bytes: 59355136
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4173
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 64
      completed_executions: 64
      failed_executions: 0
      sessions_observed: 3
      breakdown:
        edit: 1
        exec: 16
        other: 6
        read: 25
        search: 16
      unavailable_reason: null
  validation:
    total: 61
    passed: 61
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs'
        status: 'passed'
        duration_ms: 3234
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs'
        status: 'passed'
        duration_ms: 587
      - name: 'node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/telemetry-repair.plans.md'
        status: 'passed'
        duration_ms: 123
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S3-compact'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 31080302
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 11374936
    rss_bytes: 57929728
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4982
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 2330
      completed_executions: 2250
      failed_executions: 80
      sessions_observed: 34
      breakdown:
        edit: 337
        exec: 576
        other: 280
        read: 515
        search: 622
      unavailable_reason: null
  validation:
    total: 2
    passed: 2
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs'
        status: 'passed'
        duration_ms: 4976
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs'
        status: 'passed'
        duration_ms: 16645
```

```yaml
telemetry_ledger:
  schema_version: 1
  plan_id: 'telemetry-repair'
  slice_id: 'TR-S3-green'
  status: '[DONE]'
  measurement_state: 'MEASURED'
  otel_state: 'NO-DATA'
  duration_ms: 1096389
  runtime:
    node_version: 'v26.5.0'
    heap_used_bytes: 11211056
    rss_bytes: 55042048
  usage:
    token_usage:
      available: true
      source: 'dispatch_record'
      measures: 'the delivered context-token count'
      context_tokens_delivered: 4779
      prompt_tokens: null
      completion_tokens: null
      total_tokens: null
      unavailable_reason: null
    tool_executions:
      available: true
      source: 'copilot-cli-posthook-observation-window'
      measures: 'tool EXECUTIONS COMPLETED by the host CLI inside the slice dispatch window'
      scope: 'slice-dispatch-window'
      total: 153
      completed_executions: 152
      failed_executions: 1
      sessions_observed: 1
      breakdown:
        edit: 3
        exec: 39
        other: 12
        read: 57
        search: 42
      unavailable_reason: null
  validation:
    total: 2
    passed: 2
    failed: 0
    skipped: 0
    results:
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs'
        status: 'passed'
        duration_ms: 4976
      - name: 'npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs'
        status: 'passed'
        duration_ms: 16645
```

## Fix packets

**THE TWO FIX-PACKET BODIES AND ALL 9 FIX-LOOP MARKER LINES ARE PRESERVED HERE, BYTE-FOR-BYTE AND IN THEIR ORIGINAL ORDER.** They lived inside the raw archive that this compaction removes, they are structured durable evidence rather than narrative, and the plan names them as durable evidence — so they were lifted OUT of the removed region instead of being dropped with it. The nine bare `fix-loop:` marker lines that the `convergence-tracker` gate reads stay VERBATIM in `plans/completed/telemetry-repair.plans.md` under `## Latest validation evidence`.

**Original line provenance:** fix-loop markers at lines 4620, 4622, 4638, 4664, 4872, 4924, 5343, 5384, 5421; fix-packet bodies at lines 4876-4906 (`TR-S2-ledger` iteration 1) and 5388-5410 (`TR-S3-compact` iteration 1).

- fix-loop: TR-S1-db iteration 1 status=failed (THE ITERATION DID NOT CLOSE: the slice's OWN contract is GREEN and all THREE allow-listed commands pass, but the ONE consolidated gate is RED - `shared-validation` on the ambient-env class owned by the sibling slice `TR-S1-gate`, and `code-coverage` on the plan's documented exemptions TOOLING defect - and the `code-coverage` defect MASKS a REAL, SLICE-ATTRIBUTABLE coverage gap: 12 uncovered branch arms over the slice-introduced `file:`-URL and sync-interval helpers, leaving `cortex-db.mjs` at 88.88/88.88/86.36/90.9 against the gate's 100/100/100/100 threshold. NO PRODUCTION BYTE IS NEEDED; the fix is 7 owner-local cases in `scripts/mcp-semantic/tools/cortex-db.direct.test.mjs`. ITERATION 1 OF A MAXIMUM 4 BEFORE `00-helping` ESCALATION.)

- fix-loop: TR-S1-db iteration 2 status=passed (THE FIX PACKET `fix-packet-TR-S1-db-iteration-1` IS EXECUTED AND INDEPENDENTLY RE-VERIFIED BY THE TIER-1 OWNER: the 12 uncovered branch arms and the 3 uncovered functions over the slice-introduced `file:`-URL and sync-interval helpers are CLOSED by 7 owner-local CHARACTERIZATION cases added to `scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` - ZERO production bytes were changed and no file outside this slice's own `files_to_change` was touched. THIS MARKER CERTIFIES THE FIX-LOOP ITERATION ONLY, NOT A SLICE CLOSURE: `TR-S1-db` stays `[WIP]`, Step 01 stays `[WIP]`, Phase 1 stays `[WIP]`, and NO slice and NO phase is closed by this entry.)

- fix-loop: TR-S1-gate iteration 1 status=passed (THE `05-green-testing` GREEN VALIDATION ABOVE: AC-01B GREEN, 5/5 + 32/32 + 38/38 allow-listed, 29/29 slice-owned focused tests, ambient smoke PASS, `slice-advancement` `pass: true` with the `code-coverage` leg TOOLING-ERRORED only, `slice-validator` SC-01..SC-10 PASS, `convergence-tracker` `pass: true`. The slice stays `[WIP]`; NO slice status was flipped and NO phase was closed by this entry.)

- fix-loop: TR-S1-config iteration 1 status=passed (THE `05-green-testing` GREEN VALIDATION ABOVE: AC-01C GREEN in BOTH files - the ACTIVE lane bound, the dead `plans/mcp-active-binding.plans.md` reference removed, and `TURSO_AUTH_TOKEN` / `TURSO_SYNC_URL` still the EMPTY STRING; the PARSED-STRUCTURE DIFF shows EXACTLY FOUR leaf changes and NOTHING else; the THREE allow-listed commands are 5/5, 32/32 and 38/38 under the SANITIZED posture; `slice-advancement` `pass: true` with the `code-coverage` leg TOOLING-ERRORED only (a TOOLING failure, never a loop-back trigger) and the coverage obligation itself N/A for a two-JSON-config write set; `slice-validator` SC-01..SC-10 PASS; `agent-graph`, `cortex-first-search` and `convergence-tracker` all `pass: true`. The slice stays `[WIP]`; NO slice status was flipped and NO phase was closed by this entry.)

- fix-loop: TR-S2-ledger iteration 1 status=failed (THE GREEN PASS FOUND THREE DEFECTS IN THE SLICE's OWN DELIVERABLE - a truthful MEASURED 0 is refused for `duration_ms` / `context_tokens` / `tool_executions`, the `decisions` list may be EMPTY and a NULL counter may carry NO stated reason, and the opt-in trigger fires on a `## Slice summaries` line that lies INSIDE a fenced code block - so the iteration did NOT close. THE REPAIR IS THE THREE CORRECTIONS PLUS THE ROUTING-TABLE OWNERSHIP, ALL INSIDE THE SLICE's OWN WRITE SET. NO PRODUCTION BYTE WAS WRITTEN BY THIS AUTHORING INSTANCE. ITERATION 1 OF A MAXIMUM 4 BEFORE `00-helping` ESCALATION.)

<!-- fix-packet-TR-S2-ledger-iteration-1 -->

```yaml
fix_packet:
  slice_id: 'TR-S2-ledger'
  iteration: 1
  status: REQUEST_CHANGES
  goal: 'correct-the-three-summary-rules-replace-the-obsolete-tests-own-the-routing-table-and-keep-the-validation-focused'
  trigger: green-testing
  observations:
    - source: '05-green-testing'
      type: 'false-refusal'
      detail: 'A truthful MEASURED 0 is REFUSED. The loop over duration_ms, context_tokens and tool_executions in checkSummaryFields pushes the refusal that the field is 0 and that an unavailable counter is NULL with a reason and NEVER 0 whenever the measured value is 0. The refusal binds to an UNAVAILABLE counter, but unavailability is ALREADY expressed by null, so a slice that genuinely measured 0 (no tool execution, a 0 ms window) is refused for telling the truth. The corrected rule is that a measured counter is a NON-NEGATIVE whole number with 0 INCLUDED, null is the ONLY expression of an unavailable counter, and a NEGATIVE or FRACTIONAL value stays refused.'
    - source: '05-green-testing'
      type: 'incomplete-contract'
      detail: 'The decisions list may be EMPTY and a NULL counter may carry NO stated reason. The emptyList branch of checkSummaryFields treats null and the string [] as a VALID empty decisions list, the evidence branch already refuses an empty array, and NO rule requires a null counter to carry a reason, so a summary can carry context_tokens null with no reason anywhere. The corrected rule is that decisions is a NON-EMPTY list of non-empty strings, evidence names at least one durable pointer, and EVERY null counter is named EXPLICITLY by at least one decision entry that states why that counter is unavailable.'
    - source: '05-green-testing'
      type: 'false-opt-in'
      detail: 'The opt-in trigger fires on a heading INSIDE a fence. declaresSliceSummaries tests SUMMARY_SECTION_PATTERN against the WHOLE companion-log text, so a ## Slice summaries line inside a fenced example block adopts the contract for a tracker that never declared it. The corrected rule is that the declaration is a REAL heading that lies OUTSIDE every fenced code block, and the fence scan must cover fenced blocks of ANY language rather than only the yaml fences the shared extractFencedBlocks returns.'
    - source: '01-planning'
      type: 'ownership'
      detail: 'The slice edits .github/skills/tracker-handoff/SKILL.md and that skill body feeds the generated routing table source hash, so the table must be regenerated rather than hand-edited. The routing-table freshness gate is RED TODAY - measured by this instance - with expectedHash 7a01fa4346ee9fd93fc8c01ab55718911cde8444ac6fbc91849c23b1bef0e590, currentHash 65b5aae762e642889f2bdf95d3942ff79c71b4a5362cdae3685bc78e887de021, matchesExpectedBody false, 107 source files, 39 agents and 68 skills. The slice therefore owns .github/agent-skill-routing-table.md in its write set.'
    - source: '01-planning'
      type: 'obsolete-tests'
      detail: 'THE CORRECTION CONTRADICTS THREE CASES THAT ALREADY LIVE IN THE OWN TEST FILE, SO ADDING NEW CASES ALONE IS NOT ENOUGH - THE OBSOLETE CASES MUST BE REPLACED, NOT SUPERSEDED BY ADDITION. (a) slice-ledger.gate.test.mjs:1128-1141 - the case named `refuses a summary whose unavailable counter is written as 0` builds a summary whose context_tokens is 0 and asserts that the gate REFUSES it - the SUPERSEDED rule this correction deletes, because a truthful MEASURED 0 is ACCEPTED. (b) slice-ledger.gate.test.mjs:1246-1247 - inside the case named `refuses a missing, an invalid and a misnamed field`, the pair that builds a summary whose tool_executions is 0 and asserts a reason containing NEVER 0 asserts the SAME superseded refusal. (c) slice-ledger.gate.test.mjs:1230-1231 - inside the case named `accepts a summary that carries the six fields`, the two assertions that a summary whose decisions is an empty list, and a summary whose decisions is null, are both ACCEPTED assert that an EMPTY decisions list is VALID - the OTHER superseded rule this correction deletes, because decisions MUST be a NON-EMPTY list. IF THESE THREE SURVIVE, THE SUITE KEEPS ASSERTING THE CONTRACT THE SLICE IS CORRECTING, AND THE CORRECTION CANNOT GO GREEN WITHOUT BEING WEAKENED - SO THEY ARE REPLACED, NOT SUPPLEMENTED. THE LEDGER-LEVEL CASE AT slice-ledger.gate.test.mjs:541 IS NOT OBSOLETE AND IS OUT OF SCOPE - it asserts the telemetry_ledger usage rule about an UNAVAILABLE counter written as zero, which this correction does NOT touch.'
  requested_changes:
    - 'Accept a measured NON-NEGATIVE whole number for duration_ms, context_tokens and tool_executions, a truthful measured 0 INCLUDED, and keep refusing a negative or fractional value; null stays the ONLY expression of an unavailable counter.'
    - 'Require the decisions field to be a NON-EMPTY list of non-empty strings and the evidence field to name at least one durable pointer, and require EVERY null counter to be named EXPLICITLY by at least one decision entry that states why it is unavailable.'
    - 'Fire the opt-in trigger ONLY on a REAL heading that lies OUTSIDE every fenced code block, so a ## Slice summaries line inside a fenced example does not adopt the contract.'
    - 'Re-word the published contract in .github/skills/tracker-handoff/SKILL.md to the SAME rules and DELETE the superseded wording (an EMPTY list is valid, a 0 is refused) IN THE SAME STEP, so the skill and the enforcing gate can never disagree.'
    - 'Regenerate .github/agent-skill-routing-table.md with npm run agents:routing-table AFTER the skill edit, never by hand, and prove freshness with npm run agents:routing-table:gate reporting pass true and matchesExpectedBody true.'
    - 'Extend scripts/agent-customization/gates/slice-ledger.gate.test.mjs with the cases that FAIL against the current bytes and PASS against the corrected ones, AND REPLACE - NOT MERELY ADD TO - THE OBSOLETE CASES THAT ASSERT THE SUPERSEDED RULES, SO THAT NO OBSOLETE ASSERTION SURVIVES IN THE FILE. REPLACE the zero-counter refusal at slice-ledger.gate.test.mjs:1128-1141 (the case named `refuses a summary whose unavailable counter is written as 0`, which asserts that a summary whose context_tokens is 0 is REFUSED) with the INVERTED case that a truthful MEASURED 0 IS ACCEPTED. REPLACE the zero assertion at slice-ledger.gate.test.mjs:1246-1247 inside the case named `refuses a missing, an invalid and a misnamed field` (which asserts that a summary whose tool_executions is 0 produces a reason containing NEVER 0) with an assertion that a MEASURED 0 IS ACCEPTED while a NEGATIVE or FRACTIONAL value STAYS REFUSED. REPLACE the two empty-decisions assertions at slice-ledger.gate.test.mjs:1230-1231 inside the case named `accepts a summary that carries the six fields` (which assert that a summary whose decisions is an empty list, and a summary whose decisions is null, are both ACCEPTED) with assertions that an EMPTY or NULL decisions list is REFUSED with the incomplete-summary-field reason. Keep the slice validation to the four focused commands in the slice packet - NO coverage-chasing and NO broad repo-wide suite is mandated.'
```

- fix-loop: TR-S2-ledger iteration 2 status=passed (THE ITERATION-1 REFUSAL IS SUPERSEDED - THE THREE GREEN FINDINGS AND THE FOUR REQUESTED-CHANGE GROUPS ARE ALL REPAIRED INSIDE THE SLICE's OWN FOUR-FILE WRITE SET, THE SLICE's OWN FOUR FOCUSED COMMANDS ARE GREEN (76 OF 76, EXIT 0, EXIT 0, `matchesExpectedBody: true`), THE GENERATED ROUTING TABLE IS REGENERATED AND FRESH, AND THE SLICE IS CLOSED AS `pass` BY THE `07-logging` CLOSURE BELOW. NO PRODUCTION BYTE WAS WRITTEN BY THIS CLOSURE - THE REPAIR BYTES ARE THE UNSTAGED WORKTREE BYTES RECORDED UNDER DRIFT-1. ITERATION 2 OF A MAXIMUM 4 BEFORE `00-helping` ESCALATION; THIS GREEN-PASS MARKER RESETS THE CONVERGENCE COUNT TO 0.)

  - fix-loop: TR-S7-corpus-green iteration 1 status=passed — THE SLICE CLOSED ON ITS FIRST GREEN ITERATION; NO FIX LOOP WAS NEEDED AND NO OBSERVATION REMAINS OPEN AGAINST IT.

- fix-loop: TR-S3-compact iteration 1 status=failed (THE `api-contract-reviewer` DISPATCHED BY `review-coordinator` FOUND TWO BLOCKING DEFECTS IN THE SLICE's OWN DELIVERABLE — THE MIXED-CASE FORBIDDEN TOKEN `TR-S1-red` WAS COMPARED AGAINST A LOWERCASED HAYSTACK, SO THAT GUARD WAS DEAD CODE AND THE STALE POINTER COULD SURVIVE IN THE COMPACTED TITLE OR IN A SUMMARY FIELD, AND NO GUARD COVERED A BARE 32-64 CHARACTER HEX DIGEST, SO A DIGEST SUPPLIED IN A SUMMARY FIELD WAS WRITTEN VERBATIM — SO THE ITERATION DID NOT CLOSE. THE REPAIR IS THE THREE CORRECTIONS PLUS TWO CHARACTERIZATION CASES, ALL INSIDE THE SLICE's OWN WRITE SET. THE NINE EXISTING RED CASES STAY BYTE-IDENTICAL. ITERATION 1 OF A MAXIMUM 4 BEFORE `00-helping` ESCALATION.)

<!-- fix-packet-TR-S3-compact-iteration-1 -->

```yaml
fix_packet:
  slice_id: 'TR-S3-compact'
  iteration: 1
  status: REQUEST_CHANGES
  goal: 'make-the-forbidden-token-guard-case-insensitive-add-a-hex-digest-guard-enforce-the-size-invariant-and-pin-all-three-with-characterization-cases'
  trigger: specialist-review
  observations:
    - source: 'api-contract-reviewer (Tier 3, dispatched by review-coordinator)'
      type: 'dead-guard'
      detail: 'THE MIXED-CASE FORBIDDEN TOKEN NEVER FIRES. findForbiddenToken lowercases the haystack and then compares it against the RAW token, and ''TR-S1-red'' is the ONLY mixed-case entry of FORBIDDEN_OUTPUT_TOKENS, so that guard is DEAD CODE - it can never match a lowercased haystack. MEASURED BY THE REVIEWER: a source title of ''# Log about TR-S1-red pointer'' compacts with status ''compacted'' and the pointer SURVIVES, and a summary whose evidence carries ''THE OLD POINTER TR-S1-red WAS REMOVED.'' compacts with status ''compacted'' and the pointer SURVIVES. THE RED CONTRACT CANNOT SEE IT, because its fixture places the pointer ONLY inside the dropped narrative, so the case passes by the wholesale drop and NOT by the guard; the lower-case ''tool_calls'' control DOES fire, which isolates the defect to that ONE entry.'
    - source: 'api-contract-reviewer (Tier 3, dispatched by review-coordinator)'
      type: 'missing-digest-guard'
      detail: 'NO HEX-DIGEST GUARD EXISTS. FORBIDDEN_OUTPUT_TOKENS covers the digest TOKENS (''sha256'', ''sha1'', ''md5'', ''digest'') but NOTHING covers a BARE 32-64 CHARACTER HEX STRING, which the red contract names EXPLICITLY (HEX_DIGEST_PATTERN at scripts/telemetry/log-compaction.test.mjs:117, asserted at :880). MEASURED BY THE REVIEWER: a summary whose evidence carries 5ce328bb4874b96ef693940dd660a174b07a0a76a184629609608afcda574929 - the very digest the real target log records at plans/neatracing-voxel-racer.logs.md:20470 - is written VERBATIM with status ''compacted'' and NO refusal.'
    - source: 'api-contract-reviewer (Tier 3, dispatched by review-coordinator)'
      type: 'unenforced-invariant'
      detail: 'THE DOCUMENTED SIZE INVARIANT IS NEVER ENFORCED. The module docblock states at scripts/telemetry/log-compaction.mjs:47 that the compacted file is strictly smaller than the log it replaced, but the write at :810 never compares the produced size to the source size. MEASURED BY THE REVIEWER: a 19-byte source compacts to bytes_after 10305 with refusal null. The invariant holds for the real 11.6 MB target by ARITHMETIC, NOT by CONSTRUCTION.'
  requested_changes:
    - 'Compare the forbidden tokens CASE-INSENSITIVELY - lowercase BOTH the haystack AND the token before the comparison - so the mixed-case ''TR-S1-red'' entry can fire, and keep the token''s ORIGINAL spelling in the refusal message so the refusal stays RECOGNISABLE.'
    - 'Add a HEX-DIGEST GUARD that refuses the compaction when the RENDERED OUTPUT would carry a bare 32-64 character hex run (the red contract''s own pattern /\b[0-9a-f]{32,64}\b/i), BEFORE the write, so the log is left byte-for-byte unchanged on that refusal.'
    - 'ENFORCE the documented size invariant: refuse to write when the rendered compaction would NOT be smaller than the source it replaces, and keep the module docblock truthful about the behaviour that is ACTUALLY enforced.'
    - 'PIN the three corrections with CHARACTERIZATION CASES appended to scripts/telemetry/log-compaction.test.mjs - a summary field that carries the stale pointer text, a summary field that carries a bare hex digest, and a source too small for the compaction to shrink - each asserting ''refused'' with the log left byte-for-byte unchanged. THE NINE EXISTING RED CASES MUST NOT BE WEAKENED, EDITED OR REMOVED; the new cases are CHARACTERIZATION cases authored in the fix loop, NOT a red contract, and a RED-FIRST authoring of these two claims REMAINS OWED by the red-phase owner (03-red-testing).'
```

- fix-loop: TR-S3-compact iteration 2 status=passed (THE FRESH TIER-3 `api-contract-reviewer` — DISPATCHED BY A FRESH `review-coordinator`, NEVER A RECYCLED INSTANCE — RETURNED **APPROVE** WITH **ZERO** HIGH-CONFIDENCE BREAKING-CHANGE FINDINGS: ALL THREE ITERATION-1 OBSERVATIONS ARE FIXED AND PRE-WRITE, THE NINE RED CASES ARE UNWEAKENED, THE EMITTED FORMAT IS STILL PARSED BY THE REAL `slice-ledger` GATE WITH `checkSummaryFields` → `[]`, THE PUBLIC SURFACE AND THE CLI EXIT CONTRACT ARE UNCHANGED, AND THE TARGET LOG IS BYTE-FOR-BYTE UNTOUCHED. THE ITERATION-1 REFUSAL AND ITS `REQUEST_CHANGES` PACKET REMAIN VERBATIM ABOVE AND ARE SUPERSEDED, NOT DELETED. ITERATION 2 OF A MAXIMUM 4 BEFORE `00-helping` ESCALATION.)

## Independent re-verification records

**`TR-S7-corpus-diagnose` — an independent re-verification by a fresh Tier-1 `02-researching` instance.**

The slice was already `[DONE]` on arrival, with its summary block and its appended ledger block already on disk, so this act **re-verified** the recorded diagnosis instead of re-closing the slice. **No new summary block and no new ledger block were written**, the ordinal addressing of the existing pairs is unchanged, and the `slice-ledger` gate stayed green with `failures: []`. **The yaml block below is neither a slice summary nor a ledger block — it is a re-verification record, and it is deliberately carried under its own root key so the summary contract cannot miscount it and so the `duplicate-summary` reason cannot fire.**

```yaml
reverification:
  slice_id: TR-S7-corpus-diagnose
  recorded_by: '02-researching (Tier 1) - independent re-verification instance'
  recorded_on: '2026-12-02'
  kind: 'independent re-verification of an already-closed slice'
  is_summary_block: false
  is_ledger_block: false
  writes: 'no production byte, no test byte, no ledger byte, no .env byte, no dependency byte'
  routes:
    live_mcp:
      route: 'LIVE long-lived neataptic-workflow-mcp server'
      calls: 2
      chunks: []
      token_count: null
      token_count_measured: false
      dense_state: null
      unavailable_reason: 'corpus_search_failed'
      usage_available: false
      context_tokens_delivered: null
      red_1_confirmed: true
    fresh_process:
      route: 'FRESH-PROCESS probe - producer get_slice_context handler, spy-wrapped real searchContext'
      leg_a_ambient_present_no_explicit_path:
        outcome: 'THREW'
        error: 'LibsqlError - SERVER_ERROR: Server returned HTTP status 404'
        search_ms: 8807
        total_ms: 10838
        databasePath_key_present: false
      leg_b_ambient_present_explicit_local_index_path:
        outcome: 'OK'
        total_ms: 5735
        tokens: [2286, 2363]
        assembled_tokens: 4649
        dense_state: 'warm'
        token_count_measured: true
      leg_c_four_ambient_turso_vars_cleared_no_explicit_path:
        outcome: 'OK'
        total_ms: 6000
        tokens: [2286, 2363]
        assembled_tokens: 4649
        dense_state: 'warm'
      equality_proof: 'byte-identical token counts across legs B and C; core_hash is not present on the searchContext response in this instance, so the equality proof rests on the token counts'
    isolated_variable:
      ambient_turso_sync_url_is_the_single_operative_variable: true
      cortex_db_suite_with_ambient_present: '1 failed / 38 passed'
      cortex_db_suite_with_three_vars_cleared_and_sync_url_kept: '1 failed / 38 passed'
      cortex_db_suite_with_sync_url_removed: '38 passed / 38, exit 0, 0.41 s'
      direct_probe_no_argument_call: 'THREW in 6193 ms - fetch failed'
      direct_probe_explicit_local_path_call: 'OK in 8 ms'
      mechanism: 'resolveEffectiveSyncConfig (cortex-db.mjs:556-570) inherits the ambient TURSO_SYNC_URL only when no explicit databasePath is given; the hasExplicitPath gate at :557-558 guards both fallbacks'
      regression_check: 'git --no-pager diff --numstat -- scripts/ is empty; HEAD is 7f22d220 step-06; the failure is environment-sensitive and pre-existing at HEAD'
  conclusions:
    - 'THE DIAGNOSIS IS CONFIRMED, NOT CONTRADICTED - the missing explicit databasePath on the producer corpus search is the root cause, the corpus is warm and non-empty, and both reason tokens follow from that ONE cause.'
    - 'THE FIX IS STRENGTHENED, NOT CHANGED - an explicit databasePath makes BOTH the placeholder libsql://your-db.turso.io AND the ambient TURSO_SYNC_URL unreachable for the same calls, because the hasExplicitPath gate guards both fallbacks.'
    - 'THE THROW AND SUCCESS LATENCIES ARE RANGES ACROSS INSTANCES, NOT CONSTANTS - 10 652 / 11 182 / 4 751 / 10 838 ms FOR THE THROW AND 6 310 / 1 839 / 2 335 / 5 735 / 6 000 ms FOR THE SUCCESS - AND EVERY INSTANCE AGREES ON THE SINGLE VARIABLE.'
    - 'NO REPAIR WAS PERFORMED BY THIS ACT. THE FIX BELONGS TO TR-S7-corpus-fix.'
    - 'THE PLAN Handoff POINTER IS ONE SLICE BEHIND AND IS DELIBERATELY NOT RE-POINTED BY THIS ACT - the slice table now reads TR-S7-corpus-diagnose [DONE] and TR-S7-corpus-red [WIP], while the ## Handoff query block and the Known-worktree-cautions registration-surface line still name TR-S7-corpus-diagnose as the live [WIP] boundary. THE NEXT AGENT IS STILL 03-red-testing, so the pointer is not wrong about the LANE, only about the SLICE. RE-POINTING IT HERE WAS REFUSED BECAUSE plans/README.md:7 and plans/Roadmap.md:26 NAME THE SAME LIVE BOUNDARY AND ARE THE WRITE SET OF TR-S7-corpus-green, so a half-advance of the plan alone would desynchronize the plan/registration triad that the plan-sync gate validates. THE TRIAD ADVANCES TOGETHER, IN AN ATTRIBUTED ACT, IN THE OWNING SLICE.'
    - 'THE WRITE SET OF THIS ACT IS EXACTLY THE TWO FILES AC-07R AUTHORIZES - plans/telemetry-repair.plans.md AND plans/telemetry-repair.logs.md - AND EVERY EDIT IS A PURE INSERTION: EVERY REMOVED LINE IN THE CUMULATIVE DIFF AGAINST HEAD BELONGS TO THE PRIOR INSTANCES RESTRUCTURE (the plan title change, the phase header, the next_step value, the dispatch state, the stop conditions, the plan-update requirement, the NEXT BOUNDARY bullet and the ## Handoff query rewrite) and NOT to this act. plans/README.md and plans/Roadmap.md CARRY A PRE-EXISTING 1/1 UNCOMMITTED DIFF FROM THE R12 TRACKER PATCH and are NOT bytes of this act. THE ONLY OTHER WORKTREE DELTA IS THE INDEX ARTEFACT rag-index/data/freshness-manifest.json FROM THE REFRESH PAIR.'
  validation:
    producer_suite: '21 passed / 21, exit 0, 3.393 s'
    cortex_db_suite_documented_lane: '38 passed / 38, exit 0, 0.497 s (TURSO_SYNC_URL removed)'
    cortex_db_suite_outside_documented_lane: '1 failed / 38 - the pre-existing environment-sensitive case, not a regression'
    plan_sync_validator: 'PASS - 0 errors, 0 warnings, exit 0'
    slice_ledger_gate: 'PASS - checked 25, summary_blocks 25, summaries_checked 25, verdict VERIFIED, failures []'
    slice_advancement_gate: 'PASS - pass true, gateCount 4, all four sub-gates green, failedGates [], erroredGates [], timedOutGates [], severity TRIVIAL'
  cortex_gates:
    before_refresh:
      cortex_index: 'pass false - index_fresh false - the plan family is the ONLY stale family and its stalePaths are the two tracker files this slice wrote; all eight other families fresh, index_documents 1870, corpus_mcp_alive true, workflow_mcp_alive true'
      cortex_first_search: 'pass false - index_fresh false - index_documents 1870, index_chunks 23933, corpus_mcp_alive true, corpus_search_results 3'
      disposition: 'both verdicts were the self-inflicted staleness of the two tracker files this slice wrote and not a corpus defect'
    refresh_pair:
      command: 'node rag-index/build-index.mjs (with the ambient TURSO_* variables cleared in the SAME invocation) then node scripts/agent-customization/gates/cortex-index.gate.mjs --json'
      build: 'exit 0 - Semantic index: scanned 1870, indexed 2, skipped 1868, chunks 301 - the two indexed documents are the two tracker files this act wrote, so the R12 decision 20 entry and this re-verification record are now IN the index, closing the gap the Tier-3 scout flagged; the per-run indexed/skipped/chunks figures are NEVER a corpus size and NEVER a stable constant'
    after_refresh:
      cortex_index: 'pass true - index_fresh true - index_documents 1870 - exit 0 - all nine families fresh with empty stalePaths'
      cortex_first_search: 'pass true - index_fresh true - index_documents 1870, index_chunks 23943, corpus_mcp_alive true, corpus_search_results 3'
      disposition: 'BOTH CORTEX GATES ARE GREEN OVER THE FINAL BYTES - the red was the self-inflicted plan-family staleness of the two tracker files this act wrote and was never a corpus defect'
```

## Archived plan detail — pointer only, no raw archive kept

**THE VERBOSE TRACKER BODY THAT THIS LOG USED TO CARRY VERBATIM UNDER `## Archived plan detail` HAS BEEN REMOVED, NOT ARCHIVED ELSEWHERE: THIS WORKSTREAM KEEPS NO RAW ARCHIVE.** The removed region measured **1 060 343 bytes** (lines 3353-5519 of the pre-compaction file, 67.6% of it) and held the plan's own compacted-out body. The stale `## Handoff query` (63 803 bytes) was removed with it: a closed, archived tracker has no live boundary, and the archived plan's own `## Handoff query` is the authoritative one.

**WHERE THE REMOVED SUBSTANCE NOW LIVES — NOTHING DURABLE WAS DROPPED SILENTLY:**

- **The plan's own compacted-out body** (scope matrix, phases, step packets, validation gates, the verbose `## Latest validation evidence` narrative, the four-category lean telemetry review of the closed slice, the closure record of the archive-closure act, the original tracker header) stays in compact, authoritative form in `plans/completed/telemetry-repair.plans.md` (29 853 bytes, 212 lines), whose `## Scope`, `## The DONE slice index`, `## Validation gates`, `## Final state`, `## Latest validation evidence`, `## Reopen conditions` and `## Audit log` sections carry the same facts.
- **Every slice's gate transcript, ledger artefact and verdict block** survives in STRUCTURED form: the 30 `telemetry_ledger:` blocks carry their `validation:` entries with the per-command status and duration and the measured counters, and the 30 `slice_summary:` blocks carry the outcome and the evidence pointers.
- **Every fix-packet body** survives byte-for-byte in the `## Fix packets` section of this log (`TR-S2-ledger` iteration 1 and `TR-S3-compact` iteration 1), together with **all 9** `fix-loop:` marker lines the pre-compaction log carried. The nine bare `fix-loop:` marker lines the `convergence-tracker` gate reads stay verbatim in the plan.
- **The measured telemetry** — all 30 `telemetry_ledger:` blocks, the measured-baseline table and the `reverification:` record — is retained byte-for-byte and is not summarised away.

**FOLLOW-UP, NOT PERFORMED HERE (THIS ACT IS LOG-ONLY):** the archived plan still asserts, in its `## Latest validation evidence`, that the full pre-closure evidence narrative is in this log `UNDER \`## Archived plan detail\``, and that the full fix-loop marker text and its surrounding evidence are archived there verbatim. Both pointers are now stale: the target region was REMOVED rather than relocated. They should be re-pointed at this log's `## Slice summaries`, `## Appended telemetry ledger blocks` and `## Fix packets` sections in a follow-up plan edit. The archived plan was deliberately not touched by this act.

## Resolved decisions

1. **R6 and R7 are retained, corrected, and made repository-wide.** The NeatRacing log is compacted into per-slice summaries with no raw archive and no digest column — byte and line accounting only — and the compaction tool refuses any region that carries uncommitted bytes. The six-field contract (outcome, decisions, duration, context tokens, `tool_executions`, evidence) is published in `.github/skills/tracker-handoff/SKILL.md` and enforced by the `slice-ledger` gate for every tracker that declares a `## Slice summaries` section; a tracker without that section is unaffected. The counter is named `tool_executions`, never `tool_calls`, matching the repo's already-enforced `usage.tool_executions` ledger vocabulary.
2. **No agent-spend ceiling is invented.** The numeric budgets in the tree are payload-shaping caps on the retrieved context and not spend ceilings: the retrieval budgets `CONTEXT_TOKEN_BUDGET = 2_500` (`scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:90`) and `TEST_FILE_RESERVED_BUDGET = 500` (`:96`); the Cortex search-tool defaults `DEFAULT_BUDGET = 1_024` (`scripts/mcp-semantic/tools/search-context.mjs:65`, `scripts/mcp-semantic/tools/search-advanced.mjs:32`) and `DEFAULT_BUDGET = 4_096` (`rag-index/assemble-context.mjs:34`); and the chunk-count, query-count and byte caps `CONTEXT_RESULT_LIMIT = 10` (`:92`), `MAX_ACCEPTANCE_CRITERIA_QUERIES = 5` (`:98`), `INSTRUCTIONS_SOFT_LIMIT_BYTES = 2_048` (`:100`), `COMPACT_RESPONSE_LIMIT_BYTES = 16_384` (`:76`) and `ENFORCEMENT_BUDGET = 15_984` (`:86-88`) in that same workflow MCP file. None of them is a spend ceiling, and no agent-spend ceiling is enforced anywhere — no cost, no per-agent spend and no model-usage limit is enforced by the validator, the gates or the workflow MCP server; `model-routing-and-budget/SKILL.md` states exactly that.
3. **The competing lane is paused by this plan, explicitly, and the Single Active WIP Rule is restored in Step 01.** `TR-S1-lane` — hoisted out of Step 02 into Step 01, criterion `AC-02E` → `AC-01E` — flips `plans/cortex-plan-first-retrieval.plans.md` to `[PLANNED]` with every other byte preserved and re-syncs `plans/README.md` and `plans/Roadmap.md` — an owned, attributable act, never a silent demotion. Until that slice runs, two plans hold a top-level `[WIP]`; the header discloses that window instead of claiming a single active lane.
4. **No fabricated evidence survives.** No SHA-256 column (the PC-15 digest was the digest of the empty string), no tracked gzip archive, no transcribed "frozen inventory" and no "reduce tracked growth" claim the plan does not measure; every number here was measured in this repository and every future number is measured by the tool that writes it.
5. **The phase re-cut and the green-only deviation are deliberate — and the deviation is carved out where the test file does not exist (2026-12-01, this verification instance).** R3 lands in Phase 1 because a vacuous verdict would otherwise record the Phase-1 closures themselves; Phase 2 owns only the settings baseline and the compaction. `execute` reserves `green-only` for slices whose tests already exist and the 12-slice budget forbids a separate RED lane, so every `implementing` slice authors its RED case inside its own slice (the test file pre-exists, the case does not) and its criterion states the RED-then-GREEN proof — a recorded, uniform deviation, not a silent one. The prior justification was false for `TR-S4-env-mcp`: its own test file `scripts/agent-customization/mcp-env.test.mjs` does not exist on disk, so "the test file pre-exists" is not true of it and `green-only` is not available to it. That slice is therefore split: `TR-S4-env-red` (1 h, `goal: red-testing`) owns the new test file exclusively and authors the contract red-first, and `TR-S4-env-mcp` (3 h, `goal: implementing`) owns only `scripts/agent-customization/mcp-env.mjs` and `scripts/agent-customization/mcp/neataptic-gate-mcp.mjs`. The `green-only` deviation remains in force for the slices whose test file genuinely pre-exists, and the carved-out is recorded here rather than applied silently. Carried forward, not acted on: the same defect — a `green-only` justification that fails because the test file does not exist — also affects `TR-S3-compact`, whose `scripts/telemetry/log-compaction.test.mjs` does not exist; that lane is parked and blocked pending the user commit, so the fix belongs to the compaction lane's re-open and is not applied by this pass.
6. **The cross-tracker resume pointer is repaired by a slice with explicit file ownership.** The dangling `TR-S1-red` pointer in `plans/neatracing-voxel-racer.plans.md` is owned by `TR-S2-pointers`, whose `files_to_change` is exactly that one file; the NeatRacing log copy stays owned by `TR-S3-compact`, so no two slices share a write set. This authoring pass wrote no byte in the NeatRacing tracker — the repair is a slice with an owner, never a side effect of planning.
7. **The compaction emits the `## Slice summaries` heading and runs only after the uncommitted region is committed.** The target log carries no such section today, so the compaction must create and emit it — otherwise the published contract is never enforced for that tracker; and because the tool refuses regions with uncommitted bytes by design, the uncommitted region (315 lines at authoring) must be committed first.
8. **The summary contract is corrected in three places, and the correction is owned by `TR-S2-ledger`.** A measured counter is a non-negative whole number and a truthful measured `0` is accepted — the refusal binds to an unavailable counter, and unavailability is expressed as `null` and never as a fabricated `0`; `decisions` is a non-empty list of non-empty strings, `evidence` names at least one durable pointer, and every null counter is named explicitly by at least one decision entry that states why it is unavailable; and the opt-in trigger fires only on a real heading that lies outside every fenced code block, so a `## Slice summaries` line inside a fenced example does not adopt the contract. The five machine-stable reasons (`missing-summary`, `duplicate-summary`, `malformed-summary`, `unknown-summary-slice`, `incomplete-summary-field`) are unchanged, and the published skill is re-worded to the same rules with the superseded wording deleted in the same step — a published contract that disagrees with its own enforcing gate is a defect, not a style choice. The generated routing table `.github/agent-skill-routing-table.md` is now part of that slice's write set, because the skill body feeds its source hash; it is regenerated, never hand-edited.
9. **The compaction lane is blocked pending the user commit, and the one reopened step is the activation wave.** `TR-S3-compact` is `[PLANNED]` and Step 03 is parked at `[PLANNED]` — not `[DONE]`, because no slice in it is finished, and not `[WIP]`, because `mcp-plan-utils.mjs:125-130` throws when a phase carries two `[WIP]` steps. The blocker is measured, not assumed: `scripts/telemetry/log-compaction.mjs` and `scripts/telemetry/log-compaction.test.mjs` do not exist, and `git diff --numstat -- plans/neatracing-voxel-racer.logs.md` measures 315 uncommitted inserted lines, unchanged since the plan was authored. Superseded 2026-12-03 by resolved decision #28 — the tool and its test now exist and are untracked, the commit landed, and the 315-inserted-line figure is retired; this decision is historical only. The commit is a user action and is not a slice — no mutating git command is authorized in this lane. Step 04 (`TR-S4-env-red` … `TR-S4-activation-green`) is the one and only reopened step, it does not depend on the compaction, and it carries R8, R9 and R10.
10. **The activation wave is two steps of atomic ≤ 3-file slices, and the shared sanitizer lands with every consumer in the same slice (no deferred cleanup).** The prior form of this decision was rejected by the Step-04 verification findings and is replaced, not annotated: Step 04 now carries five slices and Step 05 carries five, and the seven-file single slice is gone. Step 04 (R8 the shared sanitized-environment builder and the MCP process tree, 5 slices, 10 h) holds `TR-S4-env-red` (1 h), which owns the new `scripts/agent-customization/mcp-env.test.mjs` and its four named RED cases and is the red-first lane because the file does not exist and so cannot be `green-only`; `TR-S4-env-mcp` (3 h), which owns the new `scripts/agent-customization/mcp-env.mjs` and the deletion of the gate-local `buildSanitizedEnv()` in `neataptic-gate-mcp.mjs` and the re-export that replaces it, so the duplicate never survives the slice that introduces the shared module and the RED contract goes green without editing a single line of the red slice's file; `TR-S4-env-facade` (2 h), which owns the facade spawn; `TR-S4-env-helper` (2 h), which owns the shell-free helper spawn; and `TR-S4-env-green` (2 h), the Step-04 green closure. Step 05 (the two reindex hooks, the index surface, the paused-tracker headings and the wave closure, 5 slices, 11 h) holds `TR-S4-env-hook-reindex` (2 h), `TR-S4-env-hook-freshness` (2 h), `TR-S4-surface` (2 h), `TR-S4-neatracing-headings` (2 h) and `TR-S4-activation-green` (3 h). Two steps rather than one because the `MAX_SLICES_PER_STEP = 5` cap (`plan-slice-quality.gate.mjs:25`) forbids ten implementation slices in one step, and a step requires its last slice's `goal` to be `green-testing` (`step-packet.gate.mjs:618-634`) — for a `green-only` step that is the whole ordering rule, and for the `red-green` step it is accompanied by the index-0 `red-testing` rule — so each step needs its own green closure, which is why the two steps are separate and not merged. Every slice is ≤ 4 h and ≤ 3 files, every step carries ≤ 5 slices, and the write sets are disjoint across the ten slices, so no slice writes a file another slice owns; the two tracker files are owned by the two green slices in different steps, which is the established `TR-S1-green` / `TR-S2-green` precedent.
11. **The carried claim that `plans/README.md:7` and `plans/Roadmap.md:26` carry a stale `tool calls` counter name is mislocated, and it is not re-acted.** The only two `tool calls` occurrences in the two plan index files are `plans/README.md:5` and `plans/README.md:18`, both trigger phrases inside the OpenTelemetry lane's entries and neither a counter field name; `plans/Roadmap.md` holds no `tool calls` at all and already names the counter `tool_executions`. Renaming the two trigger phrases would break trigger routing, so `TR-S4-surface` leaves them untouched. The real defects in those two entries are the stale shape (`2 phases · 3 steps · 13 slices · 39 h`), the stale Phase-1-and-Step-01 `[WIP]` tokens, the stale `Phase 2 [PLANNED]` / `Step 03` `[PLANNED]` tokens, and the stale active-slice pointer (`TR-S1-green`, named twice — once in the Step-01 clause and once in the `NEXT BOUNDARY` clause, which also carries the 2026-11-29 B1-R verification verdict) — all of which `TR-S4-surface` rewrites. The counter in a summary or a ledger is named `tool_executions`, never `tool_calls` (resolved decision #1), and `AC-05C` and `AC-05E` name it explicitly.

12. **R8's reach is bounded to eight named spawn sites in five files, and the "every spawn surface" claim is withdrawn.** The prior wording ("IMPORTED BY EVERY SPAWN SURFACE" / "CANNOT BE PROVEN TO REACH EVERY SPAWN SURFACE") was an over-claim and is not repeatable: the spawn sites that carry an ambient `TURSO_*` posture are the gate child (`scripts/agent-customization/mcp/neataptic-gate-mcp.mjs:302`, `env: buildSanitizedEnv()` at `:313`), the facade child (`scripts/agent-customization/mcp/lazy-facade-core.mjs:557`, `env: { ...process.env, ...env }`), the shell-free helper child (`scripts/agent-customization/mcp/mcp-utils.mjs:346`, which currently passes **no** `env` key at all) and the five spawn sites in the two reindex hooks (`scripts/agent-customization/hooks/post-write-reindex-hook.mjs:123`; `scripts/agent-customization/hooks/pre-dispatch-freshness-hook.mjs:156`, `:173`, `:210`, `:219`) — **eight sites in five files**. The following four sites are explicitly out of scope and are not claimed by this plan: `scripts/agent-customization/cortex/cortex-health-guard.mjs:172`, `scripts/agent-customization/cortex/cortex-self-heal.mjs:297`, `scripts/agent-customization/cortex/targeted-reindex.mjs:103` and `scripts/agent-customization/gates/cortex-index.gate.runtime.mjs:117`. The path prefix is part of the correction (2026-12-01, this verification instance): the prior text named the first three under `scripts/agent-customization/mcp/`, which is not where they live — all three resolve under `scripts/agent-customization/cortex/`, and the `:172` / `:297` / `:103` line anchors are the correct spawn lines in the real files; the fourth site is correct as named. The out-of-scope bound and its semantics are unchanged — only the path prefix was wrong — and the criterion and the stop conditions state the bound, so a slice is not allowed to claim a site it does not name.
13. **The cleared-environment posture is four variables, named.** The ambient environment of this session carries all four `TURSO_*` variables — `TURSO_AUTH_TOKEN`, `TURSO_DATABASE_URL=libsql://your-db.turso.io`, `TURSO_SYNC_INTERVAL=60` and `TURSO_SYNC_URL=libsql://neatapticts-reicek.aws-us-east-1.turso.io` — and every measurement that counts a `libsql` client is run with **all four cleared in the same invocation**. The prior forward-looking instruction ("THE THREE AMBIENT `TURSO_*` VARIABLES") named three and was corrected in `## Validation gates`; the historical evidence lines are preserved verbatim and carry a corrective annotation rather than a rewrite.
14. **The RAG slice-context is measured in a freshly spawned Node process, and a server reset is a precondition.** The live MCP server (PID 361196, started 2026-11-30 20:08:38) predates both the producer change in `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs` and the corpus re-index, and it serves an empty `chunks` array with a fabricated `token_count: 0` and **no reason token** for `TR-S4-env-mcp`, whereas a fresh Node process calling `searchContext` from `scripts/mcp-semantic/tools/search-context.mjs` with the same query and metadata filter returns a non-empty result. The fresh-spawn route is the authoritative measurement; the live-server route is credible only after a server reset. The live-server failure mode cannot be distinguished between "THE SEARCH THREW" and "THE RESPONSE HAD NO RESULTS" from the live output alone, so the recorded fact is the measured pair (live empty vs fresh non-empty) and not an asserted single mechanism; killing the harness's own MCP server was deliberately not done by the repair instance, and the reset is a precondition owned by the next lane. The fresh-process fallback is preserved and stays in place until the final restart (2026-12-01, this verification instance): it is not removed by this tracker patch, not by this step and not by any slice in it; the server reset is **deferred to the final restart** of this session and is **not** performed by this lane, so the harness's own MCP server was deliberately not killed; and any lane that receives an empty context from the `pre_execute_hook` must fall back to the fresh-process route and must record which route it used in `## Latest validation evidence`.
15. **The new `mcp-env` test is authored red-first, with canonical TDD metadata (2026-12-01, this verification instance).** `scripts/agent-customization/mcp-env.test.mjs` does not exist on disk, so Step 04's `tdd_sequence` is **`red-green`**, not `green-only`, and the step's `pre_execute_hook` is the canonical `neataptic-workflow-mcp-get_slice_context` call with `slice_id: 'TR-S4-env-red'` and `plan_path: 'plans/telemetry-repair.plans.md'`. The new first slice `TR-S4-env-red` carries `goal: red-testing`, one hour, an exactly-one-file write set (`scripts/agent-customization/mcp-env.test.mjs`), `dependencies: []`, `parallelizable: false`, and a `red_test:` block of four named cases — RED-1 (the shared module exists and exports `buildSanitizedEnv`, with the dynamic import wrapped so a module-resolution failure becomes a **named assertion failure** rather than an uncaught `ERR_MODULE_NOT_FOUND`), RED-2 (the gate's re-export is **the same function object** as the shared export — an identity assertion, never a behavioural copy), RED-3 (a child spawned while `TURSO_DATABASE_URL` is set never receives it) and RED-4 (no `TURSO_*` entry survives whatever its case and every other variable the child needs is kept) — which is exactly what `plan-yaml-lint.mjs:58-61` requires of a `goal: red-testing` slice (`DEFAULT_REQUIRED_SLICE_KEYS = ['red_test']`, `DEFAULT_RED_TEST_GOALS = ['red-testing']`). The red run is red by assertion and never by an import failure; the three implementing slices make that contract green **without editing a single line of it**, and `AC-04D` re-reads the file and reports any edit as a contract violation rather than absorbing it.
16. **The three out-of-scope cortex paths are corrected to their real homes; the bound and its semantics are unchanged (2026-12-01, this verification instance).** The prior text named `scripts/agent-customization/mcp/cortex-health-guard.mjs:172`, `scripts/agent-customization/mcp/cortex-self-heal.mjs:297` and `scripts/agent-customization/mcp/targeted-reindex.mjs:103`; **none of the three exists under `scripts/agent-customization/mcp/`** — all three resolve under `scripts/agent-customization/cortex/`, and the `:172` / `:297` / `:103` anchors are the correct spawn lines in the real files. The fourth out-of-scope site, `scripts/agent-customization/gates/cortex-index.gate.runtime.mjs:117`, is correct as named and is left alone. The correction is applied at every site that named the three paths — the R8 traceability row, the phase-2 stop conditions, the step-04 stop conditions, resolved decision #12, the repair-pass evidence entry and the `## Handoff query` — and it changes nothing else: the four sites remain out of scope and unclaimed, R8's reach remains eight named spawn sites in five files, and no slice gains or loses a write set.
17. **The fresh-process RAG fallback is preserved until the final restart (2026-12-01, this verification instance).** The fallback — a newly spawned Node process calling `searchContext` from `scripts/mcp-semantic/tools/search-context.mjs` with the same query and metadata filter the workflow MCP builds — **stays in place and is not removed by this tracker patch, not by this step and not by any slice in it**. The live-server reset is **deferred to the final restart** of this session and is **not performed** by this lane; the harness's own MCP server was deliberately not killed. The fresh-spawn route remains the authoritative measurement until the server is restarted and its reading is verified non-empty. The executing lane must fall back to it when the `pre_execute_hook` returns an empty context and must record which route it used in `## Latest validation evidence`.
18. **R11 is narrowed to the original defect: the producer preserves the first `started_monotonic_ns` across its own heartbeats, and nothing else changes (2026-12-01, the narrowing patch — this authoring instance).** The prior form of this decision was rejected by the verification findings and is replaced, not annotated. The defect is measured, not asserted: `writeDispatchRecord` (`scripts/telemetry/telemetry-contract.mjs:775-800`) stamps a fresh `started_monotonic_ns` from `process.hrtime.bigint()` whenever the caller omits one (`:784-788`); the one caller in this lane — `produceSliceDispatch` (`scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:913-970`, call site `:956`) — never passes one; `get_slice_context` (`:1229`) fires it on **every** heartbeat for the same slice identity and overwrites the same `planId__sliceId.json`; the writer (`scripts/telemetry/write-slice-ledger.mjs:804`, `const delta = process.hrtime.bigint() - base;`) therefore measures from the **last** heartbeat; and this plan's own `TR-S4-activation-green` closure record already said exactly that — its `duration_ms: 60918` was measured 'FROM THE **LAST** RE-STAMP ... AND NOT FROM THE FIRST DISPATCH OF THE SLICE'. The three intents map onto the three slices in the requested order — `TR-S6-duration-red` (red, `goal: red-testing`), `TR-S6-duration-producer` (producer implementation, `goal: implementing`) and `TR-S6-duration-green` (green closure, `goal: green-testing`) — and the `goal` tokens are forced by `step-packet.gate.mjs:618-630`, which requires the first slice of a `red-green` step to be `red-testing`, the last to be `green-testing` and every middle slice to be `implementing`; a three-slice step therefore carries exactly one `green-testing` slice and no exception is needed. The write sets are the narrowest possible: `TR-S6-duration-red` owns the **existing** producer suite `scripts/telemetry/telemetry-contract.test.mjs` (which exists on disk today, so no new test file is created); `TR-S6-duration-producer` owns the single production file `scripts/telemetry/telemetry-contract.mjs`; and `TR-S6-duration-green` owns the four tracker files — a disclosed deviation from the three-file doctrine, because splitting the registration surfaces away from the closure would leave `plans/README.md` and `plans/Roadmap.md` disagreeing with the tracker, which is the R9 lesson. The following scope is withdrawn and is not claimed by this plan anywhere: (a) the writer-side currency guard; (b) the named reason token `stale_dispatch_base`; (c) the `dispatch_seq`-mandatory change to `DISPATCH_RECORD_FIELDS`; (d) any change to the five-field payload contract; (e) any change to `scripts/telemetry/write-slice-ledger.mjs` or `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`; (f) the new test file `scripts/telemetry/duration-base.test.mjs`; and (g) the post-restart live-acceptance slice `TR-S6-duration-accept`. The preserved semantics are exactly three: the first `started_monotonic_ns` of a slice identity survives every producer heartbeat; `dispatch_seq` and `context_tokens_delivered` are refreshed from every heartbeat; and a caller-supplied base is still honoured verbatim.
19. **R11's write sets are corrected: the production fix lives in the actual producer, the red contract lives in the existing producer suite, and the helper's semantics are preserved (2026-12-01, the write-set correction — this authoring instance).** This decision supersedes the write-set clauses of resolved decision #18 and of the Step-06 narrowing patch record; both are kept as the historical trail and are not rewritten. The diagnosis in #18 stands — the helper stamps a fresh `started_monotonic_ns` when the caller omits one, the one caller never passes one, and every producer heartbeat therefore re-stamps the same slice identity. What changes is **where the fix lives**: `TR-S6-duration-producer` owns `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs` — the actual producer, where `produceSliceDispatch` (`:913`) calls `writeDispatchRecord` (`:956`) without a base — and it makes the producer read the base that is already on disk for that identity (`readDispatchRecord`) and pass it through. `TR-S6-duration-red` owns `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` — the existing suite, which already imports the producer module (`:19`) and already belongs to the `agent-customization-mjs` Jest project — and its RED-1 is **"the same slice identity dispatched twice"**: two `produceSliceDispatch` calls with the same `planPath` and the same `sliceId` and a temporary `dispatchRecordDirectory`, after which the second dispatch must still carry the **first** `started_monotonic_ns`. `scripts/telemetry/telemetry-contract.mjs` is in **no** write set and its semantics are **unchanged** — the helper's re-stamp fallback survives intact and is now reached only by a first dispatch that has no prior base, so there is **no deferred cleanup and no second base-path**; its suite and the consumer's suite are **run-only** no-regression guards. The three preserved semantics of #18 stand unchanged: the first `started_monotonic_ns` of a slice identity survives every producer heartbeat; `dispatch_seq` and `context_tokens_delivered` are refreshed from every heartbeat; and a caller-supplied base is still honoured verbatim. The Step-06 write set is therefore **one production file and one existing test file** — the producer and the direct suite.
20. **R12 is the live corpus-route defect, and `corpus_search_failed` and the null delivered-token count are one cause and one symptom — not two defects (2026-12-02, this authoring instance).** The cause was measured, not asserted. The producer's `baseOptions` (`scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:1621-1629`) carries **no** `databasePath`; `scripts/mcp-semantic/tools/search-context.mjs:252` therefore forwards `databasePath: undefined`; `scripts/mcp-semantic/tools/cortex-db.mjs:164-172` `resolveDatabasePath()` falls back to the ambient `TURSO_DATABASE_URL`, which in this repo is the **placeholder** `libsql://your-db.turso.io` from the repo-root `.env`; the libsql client throws `SERVER_ERROR: Server returned HTTP status 404` after **11 182 ms**; the producer's `catch` (`:1633-1634`) converts the throw into `REASON_CORPUS_SEARCH_FAILED` (`:206`) with `chunks: []`, `token_count: null`, `token_count_measured: false` and `dense_state: null`; `buildDeliveredTokenUsage` (`:715-750`) therefore yields `available: false` and `context_tokens_delivered: null`; and the writer sides that as `delivered_token_count_unavailable` (`scripts/telemetry/write-slice-ledger.mjs:177`). The A/B/C experiment, three fresh Node processes: (A) ambient env, no explicit path — **threw**, 11 182 ms; (B) ambient env, explicit `databasePath` = the local index — **OK, 10 chunks / 5 assembled / 900 tokens, dense warm, rerank warm**, 1 839 ms; (C) all four `TURSO_*` cleared, no explicit path — **OK and byte-identical to (B)**. The corpus is warm and non-empty; the defect is the path resolution, not the index. The fix is an explicit `databasePath` on every corpus search, because `cortex-db.mjs:113-119` documents that an explicit path beats the ambient `TURSO_DATABASE_URL`, and `scripts/agent-customization/gates/cortex-mcp-smoke.mjs:46-54` is the precedent. No environment change, no `.env` edit, no server restart, no new dependency, no writer byte and no change to the `search_context` tool's own signature. Because `rag-index/init-schema.mjs` imports `@libsql/client` at top level and the producer is deliberately dependency-light (`loadSearchContext()` dynamic-imports at `:288-298`), the `defaultDatabasePath` must be resolved through a **lazy dynamic import** — a top-level static import would pull `@libsql/client` into every producer startup. The four-slice re-cut of R12 (a `red-green` step, `tdd_sequence: red-green`, 4 slices, 10 h): `TR-S7-corpus-diagnose` (2 h, `goal: red-testing`, the live measurement and the isolation probe, writing only the two tracker files) → `TR-S7-corpus-red` (2 h, `goal: implementing` — **a gate-forced token, disclosed**: `step-packet.gate.mjs:618-630` forces a `red-green` step's index 0 to `red-testing`, its last to `green-testing` and every middle to `implementing`, so a middle slice cannot carry `red-testing`; the red contract itself lives in the **existing** `scripts/agent-customization/mcp/neataptic-workflow-mcp.direct.test.mjs` and **no new test file is created**) → `TR-S7-corpus-fix` (3 h, `goal: implementing`, the **one** production file `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs`) → `TR-S7-corpus-green` (3 h, `goal: green-testing`, a **disclosed four-file write set** — `plans/telemetry-repair.logs.md`, `plans/telemetry-repair.plans.md`, `plans/README.md`, `plans/Roadmap.md` — mirroring the `AC-06B` precedent, because splitting the registration surfaces away from the closure would leave them disagreeing with the tracker). The live-route caveat is recorded, not hand-waved: the long-lived MCP server has already imported the producer, so after the fix lands the live route needs another restart; the authoritative verification route is a **freshly spawned Node process** calling the producer's own `get_slice_context` handler with the real `searchContext`, and **which route was used must be recorded** (resolved decision #17).
21. **Step 03 is unblocked: the user's commit landed, and the compaction lane's remaining open item is the slice's own work (2026-12-02, this authoring instance).** The blocker recorded in resolved decision #9 was measured, not assumed, and it has cleared: `git --no-pager diff --numstat -- plans/neatracing-voxel-racer.logs.md` measured **zero** uncommitted lines, `git status --porcelain -- plans/ scripts/` measured **clean**, and `git --no-pager log --oneline -3 -- plans/neatracing-voxel-racer.logs.md` measured `7f22d220 step-06` on top of `e1dfdcfe opentelemetry-slice-telemetry implementation`. The 315-inserted-line figure is retired as a carried constant — it must never be re-quoted as a current measurement, and any future figure is re-measured at the moment of use. The tracker and both registration surfaces now say **unblocked**, not "BLOCKED PENDING THE USER COMMIT", and the 315-line clause is deleted from both registration surfaces in the same act (no deferred cleanup). The remaining open item is the slice's own work, not a blocker: `scripts/telemetry/log-compaction.mjs` and `scripts/telemetry/log-compaction.test.mjs` still do not exist (**superseded 2026-12-03 by resolved decision #28 — they now exist and are untracked, so this existence sub-claim is historical only; the unblock sub-claim stands**), so the lane is neither `[WIP]` nor `[DONE]` — it stays `[PLANNED]` and is **no longer parked** (the live R12 lane closed on 2026-12-02), and it opens by its own opening act, because `mcp-plan-utils.mjs:112-131` allows at most one `[WIP]` step in a phase. Step 03 keeps its three slices and its `tdd_sequence: green-only`, and that is a disclosed deviation, not an invisible one: `TR-S3-settings` is a **closed** `implementing` slice at index 0, and `step-packet.gate.mjs:618-630` forces index 0 of a `red-green` step to be `red-testing`, so re-cutting the step would violate the gate; the uniform precedent is `TR-S2-measure`, which created `scripts/agent-customization/mcp/__tests__/mcp.red.test.mjs` inside a `green-only` step — the same carve-out already applied by resolved decision #5. The step's stop conditions now require the red-then-green proof to be **measured and recorded** before the green slice may close, so the deviation is not silent. The one clause of resolved decision #5 that is now stale is its "PARKED AND BLOCKED PENDING THE USER COMMIT" wording; the commit has landed, so the compaction lane's re-open is where that `green-only`-versus-missing-test-file fix belongs — and it is still not applied by this pass. No mutating git command was run and none is authorized: the unblock is a **read-only** observation of a commit the user made.

22. **The Step-07 R12 verification verdict is a Tier-1 `00-helping` verdict, and the role deviation is recorded rather than concealed (2026-12-02, this independent verification instance).** The R12 tracker patch asked for "a fresh `01-planning` verification instance", but the verdict in `## Latest validation evidence` was granted by a fresh Tier-1 `00-helping` instance acting under direct user instruction to resolve the stall, because the Tier-1 → Tier-1 edge is not a legal delegation — the allowed edges are `0->1, 1->2, 1->3, 1->4, 2->3, 2->4, 3->4` (confirmed against the live dispatch policy) — so the verification was performed in place. It is independent in every other respect: no byte of the R12 packet was written by the verifying instance, every measurement was re-taken from scratch, the packet's contract compliance was re-verified by a separate Tier-3 `slice-validator` instance (dispatch validated first, `dispatch_allowed: true`), and the disclosed role deviation is recorded rather than presented as a `01-planning` verdict. The verdict's scope is the `TR-S7-corpus-diagnose` slice only — a dispatch authorization, not a claim that the corpus defect is fixed: the producer still carries zero `databasePath` matches and the live route still serves `chunks: []`. The `plan-readiness` and `step-packet` green-light scans are stale-marker-blind (`plan-readiness.gate.mjs:64-71`, `step-packet.gate.mjs:226-234` — both match `/green-light\s*[:=]\s*true/i` against the entire section body with no recency check), so the readiness gate was green while the authoritative latest verdict was `green-light: false`; a learning event was captured for this gate defect in the same act (`gate-defect`, status `open`, owner `00-helping`), and `plan-readiness` is therefore not a reliable stall detector and must not be treated as one. The Step-03 unblock's operative precondition still holds (the compaction target region is clean, head `7f22d220 step-06`), but the plan's literal clause "`git status --porcelain -- plans/ scripts/` IS CLEAN" is now false — it reports the two `TR-S7-corpus-green`-owned registration surfaces plus the tracker itself — and that clause is a document-accuracy finding, not a work blocker; it is recorded where it is quoted and the `[PLANNED]` lane's packet was not silently rewritten. No production byte, test byte, log byte, `.env` byte, dependency change and no mutating git command was run.

23. **The `cortex-db` suite's ambient precondition is one variable, not four, and the same gate guards both ambient fallbacks (2026-12-02, this independent re-verification instance).** The recorded precondition for `npm run jest:mjs -- --runTestsByPath scripts/mcp-semantic/tools/cortex-db.direct.test.mjs` is a four-variable ambient clearing (`TURSO_AUTH_TOKEN`, `TURSO_DATABASE_URL`, `TURSO_SYNC_INTERVAL`, `TURSO_SYNC_URL`), but the single operative variable was measured as `TURSO_SYNC_URL`: the suite fails 1 / 38 with it present and passes 38 / 38 with it removed, while removing only the other three leaves the failure in place. The mechanism is documented and measured: `resolveEffectiveSyncConfig` (`scripts/mcp-semantic/tools/cortex-db.mjs:556-570`, docstring `:540-546`) inherits the ambient `TURSO_SYNC_URL` only when no explicit `databasePath` is given, so a no-path caller silently receives an embedded replica aimed at the ambient remote instead of a plain local file — a direct A/B probe measured a no-argument call throwing in 6 193 ms against an explicit-path call OK in 8 ms. The four-variable clearing remains the correct operational posture and is not weakened: it is a super set of the one variable that matters, and it is kept so the lane stays correct if the fallback set changes. Because the `hasExplicitPath` gate at `:557-558` guards both the `resolveDatabasePath()` fallback and the `resolveEffectiveSyncConfig()` fallback, the `TR-S7-corpus-fix` contract — an explicit `databasePath` on every corpus search — makes both the placeholder `libsql://your-db.turso.io` and the ambient `TURSO_SYNC_URL` unreachable for those calls, so the fix is confirmed to cure a second ambient-contamination path beyond the one already recorded, and `TR-S7-corpus-red` should assert the explicit path itself rather than only the absence of the placeholder. The `cortex-db` failure is pre-existing at head — `git --no-pager diff --numstat -- scripts/` is empty and the head commit is `7f22d220 step-06` — so it is an environment-sensitive case and not a regression, and it is recorded here rather than repaired, because the repair belongs to `TR-S7-corpus-fix` and not to a diagnosis slice.

24. **The `TR-S3-compact` bounded summary set is six slice ids, not eight, and the correction is proven against the real gate (2026-12-02, this `01-planning` (Tier 1) decision pass).** The research's D1 eight-id set is over-scoped by two, and both of the two it adds cost an `unknown-summary-slice` refusal. The authoritative reader is the gate's own `readTrackerSlices` (`scripts/telemetry/ledger-state.mjs:312-339`), used at `slice-ledger.gate.mjs:771` and fed to `checkSummaries` (`:660-666`) as `trackerSliceIds`, and it returns exactly six ids for the racer tracker: `P5-S30-red`, `P5-S30-damping`, `P5-S30-repin`, `P5-S30-slip`, `P5-S30-green`, `P5-S30A-crossing-rebase`. `P5-S27A-green` and `P5-S27A-overlay` are `PlanUpdate:` status records and prose, not `slices:` entries — the tracker has 11 fenced blocks and zero parse failures, so nothing was silently dropped, and the tracker's own `AC-PLN-012` (`:317`) agrees with the reader: it counts eight bounded steps (steps 27..32 plus 27A plus 30A), not eight slices. Measured proof, not reasoning: the six-set and the eight-set were both rendered by the real tool into throwaway sandboxes built the way `scripts/telemetry/log-compaction.test.mjs:531-551` builds its own, and both outputs were read by the real gate — the six-set: `"summary_contract":"enforced"`, `"summary_blocks":6` and zero `unknown-summary-slice` failures; the eight-set: `"summary_blocks":8` and two `unknown-summary-slice` failures (`P5-S27A-green`, `P5-S27A-overlay`). Both refused on the same pre-existing vacuity failure (`no-done-slice-in-scope`), which is R1 and is unaffected by any compaction, so the gate is not the acceptance authority for the racer lane. The set is exactly: `P5-S30-repin` (`outcome: partial`, `tool_executions: 813` — measured, 789 `completed` / 24 `failed` / 19 sessions), `P5-S30-red` (`pass`), `P5-S30-damping` (`pass`), `P5-S30-slip` (`skipped`), `P5-S30-green` (`skipped`), `P5-S30A-crossing-rebase` (`skipped`); every null counter is named by a `decisions` entry that carries an accepted unavailability marker, and no counter is ever fabricated as `0`. The disclosed loss is 3 742 of 23 914 observed executions (15.6 %) across the four excluded ids (`P5-S27A-green` 1 321, `11` 1 177, `P5-S27A-overlay` 898, `P5-S27A-red` 346), and no other slice's counter is inflated to cover the gap — superseded 2026-12-03 by resolved decision #28: the numerator 3 742 and the four per-id figures are unchanged and were re-measured identical, but the denominator is a live count (the ledger held 24 123 rows, then 24 140 rows, and then 24 228 rows later still the same day), so the disclosure is 3 742 of the live total = 15.5 % at the 24 140 measurement point and 15.4 % at the 24 228 measurement point, and the 23 914 / 15.6 % pair is the research's 2026-12-02 measurement point, never a carried constant. The observation ledger's own `outcome` vocabulary is `completed|failed`, not the contract's `pass|fail|partial|skipped`, so the summary `outcome` is a mapping and never a copy. The boundary is a door, not a wall: if the plan owner wants more ids in the compacted log, the racer tracker's own `slices:` lists must be widened first, because a summary the tracker does not carry is a gate refusal.

25. **The summaries JSON is a throwaway input and no tracked producer is added (2026-12-02, this decision pass).** Q2 is resolved for D3: a tracked producer (`scripts/telemetry/log-compaction-summaries.mjs`) would need a fourth path in `files_to_change` (the three-file doctrine), a new tracked file and a plan re-cut — for a lane whose tool and test are both untracked already, so it would change nothing about reproducibility, and the tool stays a pure renderer. Re-derivability is secured by the `evidence` field, not by a generator: every summary names its own `path:line` anchor in the racer tracker and the observation ledger, both of which survive the compaction. The throwaway contract is fixed so the next lane cannot get it wrong: the JSON is written to a throwaway path, is not committed, and must be BOM-free — a file written by Windows PowerShell 5.1 `Set-Content -Encoding UTF8` carries a BOM and the CLI's JSON reader refuses it with exit 2. The compacted log is the only committed artifact.

26. **The dangling tracker→log batch pointers — the scope being the ten verified log batches (164, 166, 167, 168, 169, 179, 183, 186, 188, 189) — belong to the racer tracker's own plan owner and to a follow-up racer-lane slice (2026-12-02, this decision pass; the scope form restated 2026-12-03 by resolved decision #29).** Q3 is resolved, and the pointer-occurrence totals this decision originally stated (53 `batch` tokens / 39 pointer occurrences / 14 historical self-references to numbering events) are contested and not carried (superseded 2026-12-03 by resolved decision #29, the `B-F1-NUM` resolution): they reproduce only under a counting rule that no artifact in this pair states, they contradict each other across sites, and the "name no log location" label on the non-pointer tokens is itself false, because some of them name the live log batch 189. The carried scope is the ten verified log batches (164, 166, 167, 168, 169, 179, 183, 186, 188, 189), which reproduces exactly under every counting rule tried; all ten log batches exist in the log today and all ten lose their target when the body is rewritten. The work cannot be done inside `TR-S3-compact`: `plans/neatracing-voxel-racer.plans.md` is in no `files_to_change` of any slice in this plan, and it must not be re-pointed as a side effect of a compaction. The owner is the racer lane's plan owner, and the follow-up racer-lane slice must re-point every pointer in that scope at a summary or at a named commit, never leaving a dead reference. The disclosure is recorded in two places now and owed in a third: recorded — the research artifact §3.7.3, this plan's `## Latest validation evidence` and `## Resolved decisions` item #26; owed — the `TR-S3-green` `slice_summary:` block in `plans/telemetry-repair.logs.md`, which now exists (2026-12-03, the `TR-S3-green` closure) — it is the 30th `slice_summary:` block in that file (which now carries 30) and the disclosure is written in it — so the 2026-12-02 reading "does not exist yet (that file carries 28 `slice_summary:` blocks and none of them is `TR-S3-green`)" is superseded; it is the one place the disclosure can live without polluting the racer log's six-summary set (that log already declares the `## Slice summaries` section). The mitigation is the accounting, not a second copy: `## Compaction accounting` records `bytes_before`, `bytes_after`, `lines_before` and `lines_after` as a fixed point, and the removed narrative remains in the file's git history (head `7f22d220 step-06`).

27. **The stale `TR-S1-red` pointer is removed by the full-body rewrite, never by a targeted edit, and never re-introduced (2026-12-02, this decision pass).** The token lives at exactly two places — `plans/neatracing-voxel-racer.logs.md:46475` (the K-8 step-30 pause close-out heading, which names the telemetry lane's active slice) and `:46485` (the gate-invocation line) — both inside the K-8 block under the `# ===== EVIDENCE BATCH 189` section (`:46175`), and both are a cross-lane pointer inside the telemetry lane's own pause record, not part of the racer lane's resume path (the racer operative-state record is `:43693`); they disappear as a consequence of the rewrite, which replaces the whole body with the title, the `## Slice summaries` section and the `## Compaction accounting` section. The summarizer must never re-introduce the token: `FORBIDDEN_OUTPUT_TOKENS` (`scripts/telemetry/log-compaction.mjs:153-160`) includes it alongside `sha256`, `sha1`, `md5`, `digest` and the refused spelling `tool_calls`, and the scan runs on the rendered output (`findForbiddenToken`, case-insensitive), so one occurrence in any `decisions` or `evidence` field refuses the whole compaction with zero bytes written — the pointer is therefore described, never quoted. The same scan plus `HEX_DIGEST_PATTERN` (`\b[0-9a-f]{32,64}\b`) guards the other trap: the target log carries 513 `sha256` mentions, 38 `digest` mentions and 464 bare hex runs today, all removed by the rewrite, and no summary may carry any of them — a 40-hex commit SHA is a bare hex run and is refused, so every `evidence` pointer is a `path:line` or a durable file path. The tracker-side copy is a different slice's work and was not touched: the `TR-S1-red` pointer in `plans/neatracing-voxel-racer.plans.md` is owned by `TR-S2-pointers` (resolved decision #6), and the tracker copy and the log copy have different owners by design.

28. **The `TR-S3-compact` verification defects F1–F4 are corrected in the tracker, and every corrected figure is measured, never carried (2026-12-03, this `01-planning` (Tier 1) verification-repair instance).** This decision supersedes two sub-claims of earlier decisions and one carried constant, and every historical entry is annotated, not rewritten, so the prior entries stay in place as the record of what was true when they were written. (F1) The dangling-pointer set is the ten verified log batches (164, 166, 167, 168, 169, 179, 183, 186, 188, 189), and the pointer-occurrence totals this F1 clause originally carried (39 / 53 / 14) are now dropped as contested (2026-12-03, resolved decision #29, the `B-F1-NUM` resolution): they reproduce only under an unstated counting rule, they are contradicted by the 50 / 9 form split in research §3.7.0, and the "name no log location" label on the non-pointer tokens is itself false — so no occurrence total is carried, and any such figure must be re-measured at the moment of use — while the disclosure is owed in a third place (the `TR-S3-green` `slice_summary:` block in `plans/telemetry-repair.logs.md`, which does not exist yet; that file carries 28 `slice_summary:` blocks and none of them is `TR-S3-green`), and the re-pointing work remains owned by the racer lane's own plan owner and a follow-up racer-lane slice; the two live restatements that contradicted decision #26 (the in-place resolution of open question (iii) and the `## Handoff query`) now carry the correct ownership and never say that the disclosure is discharged by "not to `TR-S3-green`". (F2) `tool_executions` is measured on one of the six carried ids only — `P5-S30-repin` = 813 (789 `completed` / 24 `failed` / 19 sessions), slice-id-scoped lifetime, not dispatch-window-scoped (R9) — and the other five carry `null` as a measured absence; the 898 and the 1 321 that an earlier draft of the step-03 bullet listed belong to the excluded ids `P5-S27A-overlay` and `P5-S27A-green` and are part of the disclosed loss, never carried into a summary; the "five racer dispatch records" population is the dispatch-file set (`11`, `P5-S27A-red`, `P5-S27A-green`, `P5-S27A-overlay`, `P5-S30-repin`), not the six-set, and only `P5-S30-repin` has a dispatch record at all; and the 23 914 / 15.6 % pair is superseded — the numerator 3 742 and the four per-id figures (1 321 / 1 177 / 898 / 346) re-measured identical, but the denominator is live (the ledger held 24 123 rows, then 24 140 rows, and then 24 228 rows later still the same day, because it is appended by a concurrent act), so the disclosure is 3 742 of the live total = 15.5 % at the 24 140 measurement point and 15.4 % at the 24 228 measurement point, and a live count is quoted at the moment of use or not at all. (F3) `scripts/telemetry/log-compaction.mjs` (37 766 B) and `scripts/telemetry/log-compaction.test.mjs` (49 002 B at the moment of that measurement — superseded: the file is now 51 313 B after the F5 docblock edit, see resolved decision #30) exist and are untracked, so `TR-S3-compact` is an edit, not a creation — this supersedes the existence sub-claim of resolved decision #9 and the existence sub-claim of resolved decision #21, while the unblock sub-claim of #21 stands untouched. (F4) `git status --porcelain -- plans/ scripts/` reports nine entries, not zero, as measured 2026-12-03 (seven `M` tracked edits plus the two untracked tool files), and the operative precondition is per-file and is cleared — head `7f22d220 step-06` and an empty `git --no-pager diff --numstat -- plans/neatracing-voxel-racer.logs.md` mean zero uncommitted lines in the compaction target, which is the only region the tool's refusal measurement inspects — while the worktree-wide reading is re-measured at the moment of use. No target-log byte was written and no mutating git command was run: the compaction target `plans/neatracing-voxel-racer.logs.md` is byte-identical at 11 635 036 B / 46 488 lines with two `TR-S1-red` occurrences, zero `## Slice summaries` headings and zero `slice_summary:` blocks, and the compaction itself is `TR-S3-green`'s deliverable and was not run by this pass. This pass is a document repair, not a verification verdict and not a dispatch authorization — no slice is `[DONE]`, no production or test byte changed, and the next actor is the implementation lane (`04-implementing` → `implementation-executor`), not another planning pass. One F3-class survivor lies outside this tracker's write set and is routed, not deferred: `scripts/telemetry/log-compaction.test.mjs:9` still asserts that the tool "DOES NOT EXIST YET AND STAYS ABSENT FOR THE WHOLE RED PHASE" (re-measured false), and that file is owned by `TR-S3-compact` itself, which must correct its own stale docblock in the same step (no deferred cleanup). Superseded 2026-12-03 by resolved decisions #30 and #31: the F5 survivor was corrected in that same file by the `TR-S3-compact` act (49 002 B -> 51 313 B, prose only), `TR-S3-compact` is now `[DONE]`, and this pass's "no slice is `[DONE]`" reading is the 2026-12-03 document-repair reading and is superseded.

29. **The contested pointer totals (`B-F1-NUM`) are dropped, and the carried scope is the ten verified log batches (2026-12-03, the `B-F1-NUM` resolution).** The figures 53, 39, 14 and the 50 / 9 form split are not corrected to a new total — they are dropped, because no artifact in `plans/telemetry-repair.plans.md` or `plans/telemetry-repair.research.md` ever stated the counting rule that produces them, and the two sites carry mutually inconsistent rules: `53 = 39 + 14` reproduces exactly only under a case-sensitive lowercase substring rule, while `50` and `9` come from a case-insensitive rule under which `9` is a subset of `50` (not a disjoint part) and the third pointer form `logs batch N` is counted by neither — so no single rule makes both sites true of the same bytes, and the defect is rule-dependence, not an arithmetic slip at source. The label "historical self-references that name no log location" is itself false and is corrected: 3 of the 14 (`batches 180-189` ×2 and `evidence_batch: 189`) name the live log batch 189, and one (`tracker edit batch`) names no batch at all. The carried scope is the ten verified log batches — 164, 166, 167, 168, 169, 179, 183, 186, 188, 189 — which reproduces exactly under every counting rule tried; all ten exist in the target log today (5 as `# ===== EVIDENCE BATCH N` headings — 179, 183, 186, 188, 189 — and 5 as inline mentions only) and all ten lose their target when the body is rewritten. The re-pointing work is deferred to the racer lane's own plan owner and to a follow-up racer-lane slice, which must re-point every pointer in the scope at a summary or at a named commit and must never leave a dead reference, and any occurrence figure must be re-measured at the moment of use and never carried forward (the same doctrine as #28's F2 denominator). Re-measured read-only on 2026-12-03: the racer tracker is clean against head `7f22d220` with a last write of 2026-12-01 10:00:24 — unchanged since before the 2026-12-02 research pass that originated the figures — so nothing had drifted; the figures simply never agreed across sites. The contested claim had not propagated into the target log, which remains byte-identical at 11 635 036 B / 46 488 lines with no write. This decision supersedes only the pointer-occurrence totals; decisions #24, #25, #26, #27 and #28 (including its F2, F3, F4 and F5 clauses) are preserved unchanged, as are the six bounded summary ids, the three-path `files_to_change`, the ownership split and the three-place disclosure obligation.

30. **The `TR-S3-compact` red-then-green proof is reconstructed by replay, and the F5 stale docblock is discharged in the file that owns it (2026-12-03, this `04-implementing` (Tier 1) implementation instance).** The problem: the slice's stop condition asks for the test file to fail before the tool and pass after it, while decision #28's F3 records that the tool already exists (37 766 B, untracked) and its twelve cases are already green, so a red phase cannot be re-created by removing a file that was never in the repository. The resolution — the red state is reconstructed, not assumed: the seam branches on exactly one observable ("does `await import('./log-compaction.mjs')` resolve to a module exporting `compactLog`?"), so the red baseline is replayed by making that one import unresolvable and re-running the current test file against it: (1) copy the test file and its two helpers into a throwaway sandbox and deliberately leave `log-compaction.mjs` out (that absence is the baseline); (2) run jest against the sandbox copy. The measured result: exit 1, `Test Suites: 1 failed, 1 total`, `Tests: 12 failed, 12 total`, and zero module-resolution markers — no `Could not locate module`, no `ERR_MODULE_NOT_FOUND`, no `Test suite failed to run`, no `ENOENT`, no `Cannot find module`; every one of the twelve failures is a behavioural `expect(...).toEqual(...)` diff, so the replay measures the contract rather than a crash. The sandbox copy's SHA-256 was verified identical to the shipped file's, and `Test-Path` for the tool inside the sandbox returned `False`, so the baseline is proven absent and the test file proven unmodified. The green reading over the exact edited bytes: `npm run jest:mjs -- --runTestsByPath scripts/telemetry/log-compaction.test.mjs` → exit 0, 12/12 passed; and `npm run jest:mjs -- --runTestsByPath scripts/agent-customization/validate-vscode-settings.test.mjs` → exit 0, 38/38 passed. The F5 defect is discharged in the same act and in the file that owns it (no deferred cleanup): `scripts/telemetry/log-compaction.test.mjs:9`'s claim that the tool "DOES NOT EXIST YET AND STAYS ABSENT FOR THE WHOLE RED PHASE" was false and is now corrected, together with every other stale existence claim in that module's docblock; the file moved 49 002 B → 51 313 B; and not one behavioural assertion changed — the nine red cases and the three characterization cases are untouched. What this decision does not do: it does not run the compaction; it does not write a byte of `plans/neatracing-voxel-racer.logs.md` (still 11 635 036 B / 46 488 lines, zero `## Slice summaries` headings, zero `slice_summary:` blocks, two `TR-S1-red` occurrences) — this is the 2026-12-03 reading at the time of this decision, and it is superseded, because the file was compacted later the same day by the `TR-S3-green` closure: it now measures 12 523 B / 139 line segments (138 LF-terminated physical lines), carries the `## Slice summaries` heading and six `slice_summary:` blocks, and the two `TR-S1-red` occurrences are gone; it does not re-point the ten pointers (deferred to the racer lane, decisions #26 and #29); it does not write the third-place disclosure (owed to `TR-S3-green` in `plans/telemetry-repair.logs.md`); and it does not flip `TR-S3-compact` to `[DONE]` — the slice stays `[WIP]` because `05-green-testing` owns its closure, which is the next actor — superseded 2026-12-03 by the `TR-S3-green` closure: `05-green-testing` ran, the guarded real compaction ran, and `TR-S3-compact` is `[DONE]`, see resolved decision #31. This decision supersedes only decision #28's F5 clause and the 49 002 B test-file figure; decisions #24, #25, #26, #27, #28's F1/F2/F3/F4 clauses and #29 all stand unchanged.

31. **The compaction lane is closed, and every remaining obligation is named with its owner instead of being swept (2026-12-03, the `TR-S3-green` closure).** (a) The compaction ran for real: the guarded tool rewrote `plans/neatracing-voxel-racer.logs.md` from 11 635 036 B / 46 489 line segments (46 488 LF-terminated physical lines) to 12 523 B / 139 line segments (138 LF-terminated physical lines), emitting six six-field `slice_summary:` blocks under an emitted `## Slice summaries` heading with no digest column, no raw archive and no `tool_calls` token, and both declared step-03 commands ran green in one lane (38/38 and 12/12). (b) The line-count vocabulary is fixed once: the two figures 46 489 and 139 are the compaction tool's own segment counts (`text.split(/\r?\n/).length`), which is exactly one more than the LF-terminated physical line count of the same file (46 488 and 138); every site that called them "physical lines" is corrected in place, and the tool's emitted accounting is not hand-edited. (c) The write-set deviation is disclosed, not denied: the `TR-S3-compact` F5 act wrote `plans/telemetry-repair.plans.md` — a file named in `TR-S3-green`'s own `files_to_change` and not in `TR-S3-compact`'s — to record its own F5 discharge; no production byte changed, and the step-03 compression record now states the exception instead of claiming that no slice wrote a file another slice owns. (d) The Cortex/RAG refresh is owed and is reported separately: the index was not rebuilt in this act; the read-only `cortex-index` reading is `pass: false` with `index_fresh: false` over five stale `plan`-family paths; and per the RAG refresh rule a tracker write without a verified refresh is not a closed workstream, so the workstream status is partial while the slice outcome is `pass` (`AC-03C` does not include the refresh). (e) The two other owed items are named with their owners: the ten dangling log-batch pointers (164, 166, 167, 168, 169, 179, 183, 186, 188, 189) belong to the racer lane's own plan owner (decisions #26 and #29), and the disclosed loss is 3 742 of the live observation total, re-measured as 25 159 valid rows over 42 ids at compaction time = 14.9 % (the research's frozen "23 914 / 15.6 %" pair is retired, and the ledger is appended live, so the denominator is re-measured at the moment of use). (f) The tool remains untracked: `scripts/telemetry/log-compaction.mjs` and `scripts/telemetry/log-compaction.test.mjs` are untracked because no mutating git command is authorized in this lane, and committing them is a user action (disclosed, not a defect). (g) The stale live clauses are annotated, not rewritten: every remaining pre-closure `[WIP]`, `[PLANNED]`, "DOES NOT EXIST YET" and "THE SLICE STAYS `[WIP]`" reading in the header, the phase progression rule, `AC-03B`, the step-03 stop conditions, the `P5-S30-repin` pause clause, decisions #26, #28 and #30, the `PlanUpdate` YAML and the `## Handoff query` now carries an explicit dated supersession clause, and the `## Handoff query` is re-pointed at the new boundary.

## Compaction record

**Scope:** compaction of `plans/completed/telemetry-repair.logs.md` only. The archived tracker (`.plans.md`), its research companion (`.research.md`), the racer plan, the MCP configuration and all source files were **not** touched.

### Size

| Measure | Before | After | Delta |
| --- | --- | --- | --- |
| Bytes | 1 568 256 | 407 116 | -1 161 140 (-74.0%) |
| Lines | 5622 | 3225 | -2397 |

**Removed regions:** the `## Archived plan detail` raw archive (1 060 343 bytes, 67.6% of the file) and the stale `## Handoff query` (63 803 bytes) for an already-closed and archived workstream. **No raw archive was kept anywhere.**

**Also removed (repeated validation transcripts and stale placeholders):** the two author-pass gate TRANSCRIPT TABLES — the `### Author self-check` table and the `## Rewrite provenance` table — were replaced by one line per command that keeps the command identity, the verdict and the material evidence; they transcribed the same consolidated gate on the same tracker twice and were superseded by the 30 per-slice closure records. The stale fenced placeholder of the author pass (a `pending` note that pointed at a later VERIFICATION instance) was dropped with them.

### Identity preservation (all 30 slices)

All **30** slice identities are preserved in closure order, with no duplicates, no omissions and no renumbering: `TR-S1-db`, `TR-S1-gate`, `TR-S1-config`, `TR-S1-lane`, `TR-S1-green`, `TR-S2-measure`, `TR-S2-models`, `TR-S2-ledger`, `TR-S2-pointers`, `TR-S2-green`, `TR-S3-settings`, `TR-S4-env-mcp`, `TR-S4-env-red`, `TR-S4-env-facade`, `TR-S4-env-helper`, `TR-S4-env-green`, `TR-S4-env-hook-reindex`, `TR-S4-env-hook-freshness`, `TR-S4-surface`, `TR-S4-neatracing-headings`, `TR-S4-activation-green`, `TR-S6-duration-red`, `TR-S6-duration-producer`, `TR-S6-duration-green`, `TR-S7-corpus-diagnose`, `TR-S7-corpus-fix`, `TR-S7-corpus-red`, `TR-S7-corpus-green`, `TR-S3-compact`, `TR-S3-green`.

### Evidence preservation

- The 30 `telemetry_ledger:` blocks are **byte-identical** to the pre-compaction file; SHA-256 verified block by block.
- The `reverification:` yaml block is **byte-identical** (SHA-256 `4927b41cb89d4648`).
- The measured-baseline table is **byte-identical** (SHA-256 `a6f533cb9b1fa298`).
- Both fix-packet bodies and their two fix-loop marker lines are **byte-identical** (SHA-256 `TR-S2-ledger` = `6a82fcba3fa31510`, `TR-S3-compact` = `2341f3b623857c00`); they were lifted OUT of the removed region instead of being dropped with it.
- All 9 `fix-loop:` convergence markers the pre-compaction log carried are **byte-identical** and in their original order (original lines 4620, 4622, 4638, 4664, 4872, 4924, 5343, 5384, 5421); the archived plan keeps its own canonical set of nine markers.
- The 30 six-field `slice_summary:` blocks were compacted, not deleted: every measured number, file path and anchor present in the originals is still present, and all 30 still satisfy the gate's own field rules (`outcome` in `pass|fail|partial|skipped`, non-negative integer or explicitly-unavailable counters, non-empty `decisions` and `evidence`).
- The 31 resolved decisions are retained in `## Resolved decisions`, in order, with no duplicates.

| Ledger block | SHA-256 (first 16) |
| --- | --- |
| `TR-S1-db` | `1db14b101beb0b0f` |
| `TR-S1-gate` | `a96f131aa2dc39c3` |
| `TR-S1-config` | `b54a69387cc2c37e` |
| `TR-S1-lane` | `b6725270c87e9f55` |
| `TR-S1-green` | `f36361631292a888` |
| `TR-S2-measure` | `62ab6ac268581a5a` |
| `TR-S2-models` | `4b57faf46506168b` |
| `TR-S2-ledger` | `a7a1f02797ef8bd2` |
| `TR-S2-pointers` | `63b8b49aaad9c48c` |
| `TR-S2-green` | `ee306108e020babf` |
| `TR-S3-settings` | `844191730f8d2489` |
| `TR-S4-env-mcp` | `63915b02ff218fad` |
| `TR-S4-env-red` | `8a28ed0d526f4e6d` |
| `TR-S4-env-facade` | `37d09a095acb409c` |
| `TR-S4-env-helper` | `eff90222180590ff` |
| `TR-S4-env-green` | `27e54898e8f44d4d` |
| `TR-S4-env-hook-reindex` | `9ca0fe3b3b2e3e38` |
| `TR-S4-env-hook-freshness` | `a1461673b231037e` |
| `TR-S4-surface` | `ef0a57bbe5e1ca9c` |
| `TR-S4-neatracing-headings` | `6055b7015d91ce22` |
| `TR-S4-activation-green` | `715aa9b81b4c9160` |
| `TR-S6-duration-red` | `4bdc6fd22d07e59b` |
| `TR-S6-duration-producer` | `0642ddd9e472256b` |
| `TR-S6-duration-green` | `a3bb913498fafe75` |
| `TR-S7-corpus-diagnose` | `ae9a8df7d60b5b2a` |
| `TR-S7-corpus-fix` | `dfd71d0c4ad39028` |
| `TR-S7-corpus-red` | `2ca777347cf48211` |
| `TR-S7-corpus-green` | `7417fa79552d40e1` |
| `TR-S3-compact` | `957392325889405d` |
| `TR-S3-green` | `a0a104af76f1734a` |

### Required refresh (NOT executed)

**This log is a tracker document under `plans/completed/`, so the `plan` and `completed-plan` index families are now stale for it — and at compaction time it was ABSENT from the index entirely, not merely outdated: `cortex.load_document` on this path returned "Document not found" while the sibling `.plans.md` was indexed.** A reader who gets "Document not found" for this log before the rebuild has run is seeing that absence, not a broken path. The user instruction was *no RAG rebuild*, so the refresh is **reported, not executed**. To refresh:

```bash
node rag-index/build-index.mjs
node scripts/agent-customization/gates/cortex-index.gate.mjs --json
```

**Expected:** `index_fresh: true` with an empty `stalePaths` for the `plan` and `completed-plan` families.

### Gate evidence

- `slice-ledger` (baseline, before compaction): `pass: true`, `checked: 30`, `summaries_checked: 30`, `verdict: VERIFIED`, `summary_contract: enforced`, `failures: []`.
- `slice-ledger` (re-measured against this compacted file, same command and same plan): `pass: true`, `checked: 30`, `summaries_checked: 30`, `verdict: VERIFIED`, `summary_contract: enforced`, `failures: []` — identical to the baseline.
- The stale plan-side pointer to `## Archived plan detail` is recorded above as a required follow-up.
