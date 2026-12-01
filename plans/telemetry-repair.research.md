# Telemetry repair — research artifact

**Plan id:** `telemetry-repair` — **Tracker:** `plans/telemetry-repair.plans.md` — **companion log:** `plans/telemetry-repair.logs.md`

Read-only reconnaissance performed on 2026-11-29 by the `01-planning` (Tier 1) AUTHOR instance with four parallel read-only Tier-3 scouts. Every citation below was read off the live bytes. No production byte was changed by the research pass.

## Delegation record

| Scout | Agent type | Scope |
|---|---|---|
| `telemetry-provenance-scout` | `implementation-pattern-scout` | the provenance of every telemetry record: writer, sink, source of `duration_ms` |
| `slice-ledger-contract-mapper` | `boundary-mapper` | the slice-ledger writer, the gate, and the exact vacuity contract |
| `db-config-scout` | `repo-cortex-scout` | the local/MCP database configuration, the divergence surfaces, the standing LIBSQL fault |
| `model-budget-scout` | `implementation-pattern-scout` | every declared budget, ceiling and consumption counter in the repository |

All four dispatch packets were built through `neataptic-dispatch-mcp:build_dispatch_packet` and were accepted (`dispatch_allowed: true`, "Tier 1 may delegate to Tier 3").

---

## 1. TELEMETRY — the `duration_ms: 250` records are unit-test fixtures, not measurements

**Sole writer of the JSONL sinks.** `src/observability/telemetry/telemetry.jsonl-exporters.ts:279` (`appendFileSync`), filename resolved at `:267`, sink directory derived from the `exporter.path` of `logs/telemetry/settings.json` and resolved against the settings file's own directory (`src/observability/telemetry/telemetry.local-settings.ts:236-242`).

**The only caller aimed at the real sink is a test.** `src/observability/telemetry/telemetry.exporter.test.ts:826-850` passes a hardcoded interval `{ startMonotonicMs: 0, endMonotonicMs: 250 }` at `:845`. The exporter derives `duration_ms` at `:305`/`:307` and deliberately IGNORES a caller-supplied `durationMs` (`:296-310`); the sibling test at `:546-556` proves a supplied `999999` is discarded. The house rule "duration is derived only from a monotonic interval" is therefore already enforced — the defect is that a test writes into the REAL sink, with no teardown, while sibling tests use `mkdtempSync` at `:281`.

**Corroboration.** 9/9/9 records with one identical mtime `2026-11-27 19:38:43` (9 jest runs x 1 record per signal, append-only sink); the `metric` and `log` records carry no duration field at all; and there are ZERO production callers of `startTelemetrySession`, `createJsonlExporter` or `shutdownTelemetry` anywhere in the repository. The OpenTelemetry SDK span path in `telemetry.bootstrap.ts` `createSpanExporter` is never reached, even though `@opentelemetry/{api,sdk-trace,sdk-metrics,sdk-logs}` ARE installed (`package.json:140-145`, `:225-230`).

**The real measurement capability already exists, in layer B.** `scripts/telemetry/write-slice-ledger.mjs:792`/`:796`/`:797` computes `duration_ms` from `process.hrtime.bigint() - base`, where `base` is the dispatch record's `started_monotonic_ns` (hex string per `scripts/telemetry/telemetry-contract.mjs:784-789`). Three prior MEASURED blocks prove it: `plans/completed/opentelemetry-slice-telemetry.logs.md:3991` (`duration_ms: 635857`, `context_tokens_delivered: 9969`, `measurement_state: MEASURED`), `:3613` (981028 / 5497) and `:3821` (156740 / 9957).

**Why the live lane gets `null` — the swallowed RAG failure.** `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:1512` throws; `:1513-1515` catches; the catch yields `emptyRagContext` (`:2252-2260`, `token_count: 0`, `token_count_measured: false`); `:1184-1185` sets `measured: false`; `:675` sets `available = false`; `:690` sets `context_tokens_delivered: null`; `:910` writes `null` into the dispatch record; `write-slice-ledger.mjs:632-637` records `available: false`. **The catch carries NO reason token of its own**, so the reported `unavailable_reason` is `delivered_token_count_unavailable` — a token that means "the count could not be measured", when the truth is "the corpus was never successfully asked". A later lane must not read "unavailable" as a permanent property of the slice.

**The layer A / layer B seam is absent.** `src/observability/telemetry/telemetry.session.ts:11-16` and `telemetry.bootstrap.ts:41-43` forbid layer A from owning the slice window ("the signal layer may only CONSUME a finished snapshot"), and `write-slice-ledger.mjs` produces exactly such a finished snapshot — but no code bridges them.

**The attribution probe prose is stale.** `logs/telemetry/probe-attribution-sources.json` claims `context_tokens_delivered` and `slice_duration` are "not measured yet", while the live `buildReport()` verdict is still `demonstrated`.

---

## 2. DB-CONFIG — the local/MCP database configuration fault

**Canonical path.** `C:\NeatapticTS\rag-index\data\turso-replica.sqlite`, defined once, absolutely, at `rag-index/init-schema.mjs:6-15` (`repoRoot` = resolve of `rag-index/..`; `defaultDatabasePath` = `repoRoot/rag-index/data/turso-replica.sqlite`). `rag-index/data/` holds only `turso-replica.sqlite` (1.04 GB), `test-client.sqlite` (0 B), `neataptic.db` (0 B), plus `corpus-hash.json`, `cortex-self-heal-state.json` and `freshness-manifest.json` — NO sync-metadata file, so the crash fails before it writes anything.

**A relative `file:` URL resolves against the process CWD, and there is no repo-root anchoring anywhere.**

| Step | Evidence |
|---|---|
| relative `file:` URLs are deliberately supported | `node_modules/@libsql/core/lib-esm/uri.js:1-4` |
| the relative path is kept verbatim | `node_modules/@libsql/core/lib-esm/uri.js:5-16` |
| preserved into `config.path` | `node_modules/@libsql/core/lib-esm/config.js:74` |
| handed to the native driver as a filesystem path | `node_modules/@libsql/client/lib-esm/sqlite3.js:38-40`, `:49` -> `node_modules/libsql/index.js:75-89` |

The native driver opens that relative path against the process CWD. It lands on the canonical path ONLY because the facade pins `cwd: repoRoot` (`scripts/agent-customization/mcp/lazy-facade-core.mjs:561`; `repoRoot` = `MCP_REPO_ROOT` at `:82` -> `scripts/agent-customization/mcp/mcp-utils.mjs:46-49`).

**Latent hazard.** `node_modules/libsql/index.js:69-71` — "If the database file pointed to by `path` does not exists, it will be created." A CWD drift therefore SILENTLY CREATES an empty SQLite file: a silent-empty-index mode, not a crash.

**Where the configs diverge.**

| Surface | `TURSO_DATABASE_URL` | `TURSO_SYNC_URL` | Relative? |
|---|---|---|---|
| `.mcp.json:29` / `:31` | `file:./rag-index/data/turso-replica.sqlite` | `""` | yes (CWD) |
| `.vscode/mcp.json:13` / `:15` | identical | `""` | yes (CWD) |
| `.env:1` / `.env:3` (repo root, git-ignored via `.gitignore:52`) | `libsql://your-db.turso.io` (the README placeholder) | `libsql://neatapticts-reicek.aws-us-east-1.turso.io` | n/a — WINS BY INHERITANCE |
| `rag-index/init-schema.mjs:10-15` | compiled-in ABSOLUTE | — | no |
| `rag-index/init-turso.mjs:62` | `file:rag-index/data/turso-replica.sqlite` (no `./`) | — | yes |
| `rag-index/validate-turso-index.mjs:76` | `file:rag-index/data/turso-replica.sqlite` (no `./`) | — | yes |
| `scripts/mcp-semantic/tools/cortex-db.mjs:56-57` | env VERBATIM, the caller arg DISCARDED | `:102` unconditional | — |
| `README.md:263`, `:274`; `rag-index/README.md:31` | `file:./rag-index/data/turso-replica.sqlite` | documents `libsql://my-db.turso.io` | yes |

**D1 — the root cause.** `.env` declares a CLOUD primary plus a REMOTE sync target; `.mcp.json` and `.vscode/mcp.json` declare a LOCAL `file:` replica with an EMPTY sync URL. `.env` is the on-disk origin of the ambient values that break the gate. The prior plan note at `plans/neatracing-voxel-racer.plans.md:1341` clause 8 describes these values as "the session environment ... NOT A REPOSITORY SURFACE" — that is INCOMPLETE: they are persisted in an untracked working-tree file at a fixed path. `.env:2` also carries a `TURSO_AUTH_TOKEN`; its value is not reproduced anywhere in this plan.

**D3 — documented-vs-implemented, inside one file.** `scripts/mcp-semantic/tools/cortex-db.mjs:41-46` JSDoc: "from an EXPLICIT OVERRIDE, the `TURSO_DATABASE_URL` environment variable, or the compiled-in default path". The code at `:56-57` does the opposite — env first, explicit `databasePath` discarded.

**D4 — the `syncUrl` divergence.** `cortex-db.mjs:102` is the ONLY production `createClient` site in the repository that attaches `syncUrl`. Every other production site uses an absolute `pathToFileURL(...)` and never sets it: `rag-index/init-schema.mjs:117`, `rag-index/validate-index.mjs:415`, `rag-index/init-turso.mjs:310-314`, `rag-index/validate-turso-index.mjs:778-784`, `rag-index/update-rag.mjs:391-392`, `rag-index/embed-index.mjs:134`, `rag-index/build-browser-snapshot.mjs:29`, `:65`, `rag-index/build-term-index.mjs:436`, `rag-index/query-index.mjs:57`, `rag-index/validate-embeddings.mjs:39`, `rag-index/eval-embeddings.mjs:161`. (Only `rag-index/perf-benchmark.mjs:347-349` sets it, deliberately, for a dedicated embedded-replica measurement.) **That single divergence is why only the gate crashes and the MCP server does not.**

**The standing "cortex-index LIBSQL fault" — reproduced, and it is ENV-driven, not index-driven.** Full chain:

1. `scripts/agent-customization/mcp/neataptic-gate-mcp.mjs:253-262` — `spawnSync('node', [scriptPath, '--json', ...], { encoding, timeout, maxBuffer, cwd: MCP_REPO_ROOT })` — **no `env` key**, so the gate child inherits the gate server's `process.env` verbatim. The gate server has no TURSO env of its own (`.mcp.json:36-39`, `.vscode/mcp.json:20-23` — only the `cortex` server carries one), so the ambient values win.
2. `scripts/agent-customization/gates/cortex-index.gate.mjs:14` — `path.resolve(options.databasePath ?? d.databasePath)` -> canonical absolute path.
3. `scripts/agent-customization/gates/cortex-index.gate.mjs:65` — `snapshotCurrency = await snapshotCurrencyFn({ databasePath, ... })` (the last awaited step).
4. `scripts/agent-customization/gates/cortex-index.gate.runtime.mjs:82` — `const client = await getTursoClient(databasePath);`
5. `scripts/mcp-semantic/tools/cortex-db.mjs:102` — `clientConfig.syncUrl = process.env.TURSO_SYNC_URL;` — UNCONDITIONAL: no `file:`-scheme check, no placeholder rejection, no "primary is cloud => sync is meaningless" check.
6. `scripts/mcp-semantic/tools/cortex-db.mjs:110` -> `node_modules/@libsql/client/lib-esm/sqlite3.js:44`, `:49` -> `node_modules/libsql/index.js:88-89` — `if (opts && opts.syncUrl) { ... databaseOpenWithSync(path, opts.syncUrl, ...) }` -> native embedded-replica open -> OS error 123.

**Why only this half crashes.** `getTursoClient(databasePath)` at `cortex-db.mjs:88` uses the EXPLICIT path (`databasePath ?? resolveDatabasePath()`), so the gate opens the LOCAL absolute file and then attaches the ambient REMOTE sync URL. That local-primary + remote-sync combination is exactly the embedded-replica mode described at `README.md:284-289` and `plans/completed/turso-rag-migration.plans.md:206-207`, and it is what dies on Windows. The index-validator half is immune because `rag-index/validate-index.mjs:415` builds a plain absolute client with no `syncUrl`.

**The compounding non-crash half.** `scripts/agent-customization/gates/cortex-mcp-smoke.mjs:15` calls `resolveDatabasePath(options.databasePath)` -> `cortex-db.mjs:56-57` returns the ambient `TURSO_DATABASE_URL` VERBATIM, discarding the caller's explicit absolute path -> `:18` `existsSync(databasePath)` is false for a URL string -> `failReport` "Semantic index is missing or empty." — while the index holds 1 867 documents and 23 597 chunks. **The smoke message is the exact inverse of the truth.** `--databasePath` cannot rescue it: the flag is plumbed at `cortex-index.gate.mjs:14` and `cortex-first-search.gate.mjs:27-28`, then thrown away inside `resolveDatabasePath()`.

**D5 — the gate has no DB-error guard.** `cortex-index.gate.mjs:65` -> `cortex-index.gate.runtime.mjs:82` throws -> uncaught -> the gate dies before `cortex-index.gate.mjs:167` can print JSON.

**Measured.** `gate=cortex-index` -> CRASH, no JSON. `gate=cortex-first-search` -> `{"pass":false,"evidence":{"database_path":"C:\\NeatapticTS\\rag-index\\data\\turso-replica.sqlite","index_documents":1867,"index_chunks":23597,"index_fresh":false,"corpus_mcp_alive":false,"corpus_search_results":0},"fixHint":"Stale paths detected. Run: node rag-index/build-index.mjs"}` — `corpus_mcp_alive: false` is the env-shadowed smoke half; `index_fresh: false` is GENUINE staleness. `cortex index_stats` -> `{"total_documents":1867,"total_chunks":23597,"total_families":9,"last_build_timestamp":"2026-11-29T02:06:24.506Z","ann":{"strategy":"diskann","vector_type":"F8_BLOB","quantization":"8-bit"}}` — the MCP server is HEALTHY; it is the GATE PROCESS that is broken.

**The `os error 123` is a Windows filename defect, not an index defect.** A lane reading it as "stale index" will rebuild for nothing.

**Genuine staleness, independent of the env fault.** `rag-index/data/freshness-manifest.json` -> family `plan`: `fresh: false`, `stalePaths: ["plans/neatracing-voxel-racer.plans.md"]`. The other eight families (`ts-source`, `completed-plan`, `demo`, `test`, `root-doc`, `skill`, `agent`, `copilot-instructions`) are fresh with empty `stalePaths`.

### CORTEX_HEALTH_FINDING records (from `db-config-scout`)

- `scripts/mcp-semantic/tools/cortex-db.mjs:102` — HYBRID_CONFIG_DRIFT — the unconditional `syncUrl` is the only production `createClient` site that attaches it; a local `file:` primary plus the ambient remote sync URL enters the native embedded-replica branch at `node_modules/libsql/index.js:88-89` and dies with OS error 123. Route: `00-helping`. Confidence HIGH.
- `scripts/mcp-semantic/tools/cortex-db.mjs:56-57` — HYBRID_CONFIG_DRIFT — the env URL is returned verbatim and the caller's explicit path discarded, contradicting the file's own JSDoc at `:41-46`; `cortex-mcp-smoke.mjs:15-18` then `existsSync`s a URL string and reports "Semantic index is missing or empty" for a populated index. Route: `00-helping`. Confidence HIGH.
- `.env:1`, `.env:3` — HYBRID_CONFIG_DRIFT — the untracked `.env` declares a placeholder primary and a remote sync target that disagree with both tracked MCP configuration files, and they are inherited by the gate subprocess because `neataptic-gate-mcp.mjs:253-262` spawns with no env override. `.env:2` also carries a `TURSO_AUTH_TOKEN` value (NOT reproduced here). Route: `00-helping`. Confidence HIGH.
- `scripts/agent-customization/mcp/neataptic-gate-mcp.mjs:253-262` + `scripts/agent-customization/gates/cortex-index.gate.mjs:65` — HYBRID_CONFIG_DRIFT — gate children inherit the ambient env verbatim and the gate has no try/catch around the DB open, so a thrown DB error kills the gate with raw native stderr and no JSON contract. Route: `00-helping`. Confidence HIGH.
- `plans/neatracing-voxel-racer.plans.md` (family `plan`) — STALE_INDEX — freshness shows `fresh: false` with `stalePaths: ["plans/neatracing-voxel-racer.plans.md"]`; the other eight families are fresh. Route: `repo-cortex-workflow`. Confidence HIGH.
- `.mcp.json:29`, `.vscode/mcp.json:13` — HYBRID_CONFIG_DRIFT — the declared URL is CWD-relative with no repo-root anchoring, so it is correct only while the process CWD equals the repo root; it currently does, via `lazy-facade-core.mjs:561`. Route: `00-helping`. Confidence MEDIUM.

**Documented host workaround (no source edit):** run the gates with `TURSO_DATABASE_URL` and `TURSO_SYNC_URL` unset, or set them to the tracked MCP values. **Do NOT rebuild the index in response to the LIBSQL fault** — the index is present and, apart from one plan path, fresh.

### MEASURED A/B PROOF (2026-11-29, the `01-planning` author instance — this closes the CORTEX_HEALTH_FINDING records above with a reproducible single-factor experiment)

The SAME command was run TWICE in one session with NOTHING else changed:

```
node scripts/agent-customization/gates/cortex-index.gate.mjs --json
```

| Run | Ambient `TURSO_DATABASE_URL` / `TURSO_SYNC_URL` / `TURSO_AUTH_TOKEN` | Result |
|---|---|---|
| **A** | INHERITED from the ambient `.env` | **CRASH** — native `libsql` stderr: `Error: sync error: io: msg=metadata file exists, err=The filename, directory name, or volume label syntax is incorrect. (os error 123)` at `node_modules/libsql/index.js:89` → `this.db = databaseOpenWithSync(path, opts.syncUrl, authToken, …)`. **NO JSON IS PRINTED**, which is why `neataptic-gate-mcp.mjs:264-286` reports "did not return valid JSON". |
| **B** | CLEARED (all three unset) | **PASS** — `"pass": true`, `index_fresh: true`, `index_documents: 1868`, `corpus_mcp_alive: true`, `workflow_mcp_alive: true`, all NINE families `fresh: true` with empty `stalePaths`. |

**Conclusion.** The index was NEVER broken and the gate logic was NEVER wrong: the defect is the combination of (i) `neataptic-gate-mcp.mjs:253-262` spawning the gate child with NO `env` key, so the ambient `.env` reaches it verbatim, and (ii) `cortex-db.mjs:102` attaching `syncUrl` unconditionally — the ONLY production `createClient` site in the repo that does so. The sync-enabled native path is then entered with a URL-shaped `path`, and Windows rejects the derived metadata filename with OS error 123. This is precisely the "stale index" red herring that the `STALE_INDEX` finding above represents, and it is why slice `TR-S1-gate` must sanitise the child environment AND slice `TR-S1-db` must make `syncUrl` conditional.

**Index refresh performed (2026-11-29, the author instance).** `node rag-index/reindex-plan-family.mjs --files=plans/telemetry-repair.plans.md --files=plans/neatracing-voxel-racer.plans.md` (it accepts ONLY `*.plans.md` paths — `normalizePlanPaths` at `:251-263` filters every other candidate to `null`) plus `node rag-index/build-index.mjs --files=plans/README.md --files=plans/Roadmap.md`. The `plan` family is now `fresh: true` with an empty `stalePaths`. **No index rebuild was performed in response to the LIBSQL fault.**

### THE UNIFIED ROOT CAUSE — R1 AND R2 ARE ONE DEFECT, MEASURED A/B (2026-11-29, the `01-planning` author instance)

The **same** in-process `searchContext` call that the workflow MCP makes at `neataptic-workflow-mcp.mjs:1512` (via the lazy import at `:262-266` of `scripts/mcp-semantic/tools/search-context.mjs`) was executed TWICE in one session, with the IDENTICAL query, the IDENTICAL metadata filter and the IDENTICAL options, and with NOTHING else changed:

```
searchContext({
  query: 'red lane database-configuration',
  limit: 10, budget: 2500, include_metadata: true,
  context_format: 'json', expand_query: true, use_rerank: true,
  metadata: { filter: { op:'or', predicates: [
    { op:'like', field:'file_path', value:'%telemetry-repair%' },
    { op:'or', predicates:[
      { op:'like', field:'file_path', value:'%scripts/mcp-semantic/tools/cortex-db.test.ts%' },
      { op:'like', field:'file_path', value:'%scripts/agent-customization/gates/cortex-index.gate.runtime.direct.test.mjs%' } ] } ] } },
})
```

| Run | Ambient `TURSO_DATABASE_URL` / `TURSO_SYNC_URL` / `TURSO_AUTH_TOKEN` | Result |
|---|---|---|
| **A** | INHERITED | **`THREW: SERVER_ERROR: Server returned HTTP status 404`** — the placeholder primary `libsql://your-db.turso.io` is handed to the driver (because `cortex-db.mjs:56-57` returns the env URL verbatim and discards `databasePath`), the driver reaches for that host, and the remote call FAILS. The promise REJECTS. |
| **B** | CLEARED | **`OK token_count=2466 chunks_in_context=7`** — the SAME query, the SAME filter, the SAME options produce a FULLY MEASURED context (`total_chunks_retrieved: 20`, `tokens_used: 2466`, `context_budget_consumed: 2466 / 2500`, `budget_remaining: 34`, `dense_state: "warm"`, `rerank_state: "warm"`). |

**The live symptom, reproduced on the FIRST slice of the new plan.** `neataptic-workflow-mcp:get_slice_context slice_id=TR-S1-red` returned:

```
"context": { "query": "red lane database-configuration", "text": "", "chunks": [], "token_count": 0, "token_count_measured": false, "dense_state": null }
"usage": { "available": false, "context_tokens_delivered": null, "prompt_tokens": null, "completion_tokens": null, "total_tokens": null, "unavailable_reason": "delivered_token_count_unavailable" }
```

while a DIRECT `cortex search_context` with the SAME query and the SAME filter returned `token_count: 2466`. The corpus was healthy the whole time.

**The exact loss path, line by line.**

1. `neataptic-workflow-mcp.mjs:1512` — `await searchContextFn({ ...baseOptions, query })` — the in-process call REJECTS with `SERVER_ERROR: … 404`.
2. `neataptic-workflow-mcp.mjs:1513-1515` — `catch { return emptyRagContext(primaryQuery); }` — **the error is discarded with NO reason token.** This is defect **G1**.
3. `neataptic-workflow-mcp.mjs:2252-2260` — `emptyRagContext` returns `token_count: 0` with `token_count_measured: false`. The JSDoc is explicit: "a measured zero and an unmeasured count are different quantities, and only the second one is unavailable." The value 0 here is a PLACEHOLDER, not a measurement.
4. `neataptic-workflow-mcp.mjs:1184-1185` — `measured: false` → `neataptic-workflow-mcp.mjs:675` `available = sourceIsDemonstrated && countIsMeasured` → `false`.
5. `neataptic-workflow-mcp.mjs:690` — `context_tokens_delivered: null`.
6. `neataptic-workflow-mcp.mjs:910` — the dispatch record carries `context_tokens_delivered: null`.
7. `scripts/telemetry/write-slice-ledger.mjs:632-637` — `available: false` → the ledger block records `usage.available: false` with `unavailable_reason: delivered_token_count_unavailable`.

**WHY THE `cortex` MCP SERVER IS HEALTHY WHILE THE IN-PROCESS PATH IS BROKEN.** `scripts/mcp-semantic/repo-cortex-mcp.mjs:594-602` passes an EXPLICIT `databasePath` into `searchContext`, AND the server is launched with its OWN `env` block (`.vscode/mcp.json` / `.mcp.json`): `TURSO_DATABASE_URL: "file:./rag-index/data/turso-replica.sqlite"` (a LOCAL `file:` URL) and `TURSO_SYNC_URL: ""` (EMPTY). The server therefore never inherits the ambient cloud placeholder, and the facade pins `cwd: repoRoot` (`scripts/agent-customization/mcp/lazy-facade-core.mjs:561`) so the relative `file:` URL resolves to `C:\NeatapticTS\rag-index\data\turso-replica.sqlite`. The `neataptic-workflow-mcp` server has NO `env` block, so ITS in-process `searchContext` inherits the ambient `.env` and reaches the placeholder.

**CONSEQUENCE FOR THE PLAN.** R1 and R2 are ONE defect with ONE fix: the database-resolution precedence (`cortex-db.mjs:56-57`) plus the unconditional `syncUrl` (`:102`). Fixing `TR-S1-db` alone repairs BOTH the gate crash AND the delivered-context token loss. Two additional obligations follow, and they are the real content of R2:

- **The reason token must survive.** The catch at `:1513-1515` MUST carry a machine-stable reason so the ledger records WHY the count was unavailable (`corpus_search_failed`, `no_matching_chunk_in_scope`, `client_unavailable`) instead of the content-free `delivered_token_count_unavailable`.
- **The measurement must be demonstrable.** After the fix, `context.token_count_measured` MUST be `true` and `usage.available` MUST be `true` with a NON-NULL `context_tokens_delivered`, measured on a REAL slice context — not on a synthetic probe.

---

## 3. LEDGER — the slice-ledger contract and the vacuity hole

**Sole writer of the `telemetry_ledger:` block.** `scripts/telemetry/write-slice-ledger.mjs` (`:2-13` doc, `:704 main`, `:727` companion-log path via `planStem()` `:344-348` + `companionLogPath()` `:358-361`). `scripts/telemetry/ledger-state.mjs:15-23` and `scripts/agent-customization/gates/slice-ledger.gate.mjs:26-29` are strictly READ-ONLY.

**Root key and fence.** `scripts/telemetry/telemetry-contract.mjs:62` (`LEDGER_ROOT_KEY = 'telemetry_ledger'`), `:69` (`LEDGER_FENCE_LANGUAGE = 'yaml'`), `:477`, `:599-602` (`emitLedgerBlock`).

**Writer decision ladder (`write-slice-ledger.mjs:704`).** Requires `--plan` + `--slice`; `plan_id` = `--plan-id` or the plan stem; dispatch dir = `--dispatch-dir` or `logs/slice-ledger/dispatch`; observation log = `NEATAPTIC_OBSERVATION_LOG_PATH` else the sibling `tool-executions.jsonl`; refusal #1 a corrupt transient record -> exit 1 (`:740-748`); an IDEMPOTENT NO-OP when a block for the same `(plan_id, slice_id)` exists with `schema_version === 1` -> exit 0 (`:755-775`); else assemble (`:826-845`) -> validate (`:846-852`, refuse + exit 1 on error) -> emit (`:854`) -> `writeFileSync` replace if stale-schema else `appendFileSync` (`:857-873`); delete the transient record (`:876-880`) + prune residue (`:886`).

**Gate vacuity.** `scripts/agent-customization/gates/slice-ledger.gate.mjs:317` `const vacuous = inScope.length === 0;` · `:328` `checked: inScope.length` · `:330` `verdict: 'VACUOUS' | 'VERIFIED'` · `:63` `VACUITY_REASON = 'no-done-slice-in-scope'`. `inScope` = tracker slices (`readTrackerSlices` `ledger-state.mjs:312-339`, requiring a non-empty `slice_id` at `:327-335`) filtered by `isDone` (`:350-352`, regex `/\[\s*DONE\s*\]/i`) and by the pre-existing set (`gate:154-164` = the `--pre-existing-done` CSV UNION the slices ordered BEFORE the activation marker; built-in fallback marker `OT-V2-2` at `:59`, tracker key `ledger_activation_marker` at `ledger-state.mjs:322-323`; `:160` adds the ordered-before set only when `markerIndex > 0`).

**The vacuity traps.** A ledger block whose `plan_id`/`slice_id` does not match an in-scope tracker slice does NOT make the gate non-vacuous — it is only `unattributable-ledger` when unparsable or missing `slice_id` (`gate:286-301`). A block whose `plan_id` differs from `planStem(planPath)` is filtered out (`gate:211-215`, `:274`).

**Non-vacuous requires ALL of:** (1) at least one fenced yaml block in the plan with a `slices:` list containing a `[DONE]` entry; (2) that slice id NOT in the pre-existing set; (3) exactly ONE block for that `(plan_id, slice_id)` (`missing-ledger` `:217-224`, `duplicate-ledger` `:225-233`), schema-valid (`invalid-ledger` `:234-242`); plus the gate-only rules at `:181-200`: an available `usage.tool_executions` counter must carry a non-empty `scope` (`:185-189`) and `measurement_state` must not be `CORRUPT` (`:191-193`).

**Gate invocation is direct (it is NOT in the `run_gate_check` enum):** `node scripts/agent-customization/gates/slice-ledger.gate.mjs --json --plan=<plan>` (per `scripts/agent-customization/skills/tracker-handoff/SKILL.md:375`).

**`measurement_state` / `duration_ms` resolution — two independent paths, deliberately apart from layer A.**

- WRITE time (`write-slice-ledger.mjs:779-799`): start `UNAVAILABLE` + `duration_ms: null`; `UNAVAILABLE` + reason `dispatch_record_missing` (`:781`, token `:142`); `--recover` -> `slice_interrupted` (`:783-785`, token `:165`); a record without a monotonic base -> `dispatch_record_without_monotonic_base` (`:789-791`, token `:150`); a negative delta -> `negative_monotonic_delta` (`:793-795`, token `:157`); otherwise `measurementState = 'MEASURED'`, `durationMs = Number(delta / 1_000_000n)`, reason `null`. Persisted at `:830` / `:832`.
- READ time (`ledger-state.mjs:514-563` `classifyLayerB`): CORRUPT wins (`:517-524`); else the LAST matching ledger block wins (`:533-537`): MEASURED -> `duration_ms` only if it is a number (`:538-545`); CORRUPT -> null (`:547-552`); otherwise UNAVAILABLE + null (`:554-557`); no block -> UNAVAILABLE + null with the reason "no ledger block records a measurement of this slice" (`:560-563`). Exposed at `:597-598`.
- Layer A states are computed SEPARATELY (`ledger-state.mjs:434-482`: missing settings -> DISABLED, unparsable -> CORRUPT, schema mismatch -> STALE, `enabled !== true` -> DISABLED, enabled-but-no-record -> NO-DATA, otherwise ENABLED). The independence is explicit at `write-slice-ledger.mjs:82-90`, `ledger-state.mjs:15-22` and `gate:15-24`, `:336-345` — the gate REFUSES to treat layer A as an exemption.
- NULL, NEVER ZERO is a hard contract: `telemetry-contract.mjs:623-664` (`validateUsageCounter` rejects a non-null numeric field on an unavailable counter); `write-slice-ledger.mjs:631-651` (`buildUsage`).
- The writer never emits `CORRUPT` — a corrupt record refuses the write (`:744-748`).
- The two input producers: the transient dispatch record (`neataptic-workflow-mcp.mjs:907` `writeDispatchRecord`; contract `telemetry-contract.mjs:775-798`) and the tool-execution observation log (`scripts/agent-customization/hooks/slice-usage-hook.mjs`, read at `write-slice-ledger.mjs:515-570`).

**The prior closure that already named the hole.** The closed `P5-S27A-green` lane recorded the `slice-ledger` gate as `verdict: VACUOUS, checked: 0` with reason `no-done-slice-in-scope`, `llm_token_consumption` UNAVAILABLE, `session_to_slice_binding` UNAVAILABLE, and `get_slice_context` returning `usage.available: false` with `unavailable_reason: delivered_token_count_unavailable` (`plans/neatracing-voxel-racer.logs.md`, evidence batch 189 region).

---

## 4. BUDGET — model-consumption limits: NONE EXIST

**No ceiling is declared anywhere.** `.github/skills/model-routing-and-budget/SKILL.md` declares model NAMES per phase and tier only (`:41-64`, `:68-79`, `:83-95`) — no token figure anywhere. Its diagram step "Check context budget -> Within budget?" (`:53-58`) references a budget that is never defined. The "cost-tier restriction" (`:66`, `:129`) only bars `GPT-5.5 (copilot)` from frontmatter — a session-local NAME restriction, not a spend ceiling.

**The only enforcement is a model-NAME allow-list.** `scripts/agent-customization/validate-agent-frontmatter.mjs:107-111` `strictAllowedModels` holds THREE IDENTICAL STRINGS (degenerate — the tier-distinct names collapsed to one), enforced at `:388-393` via `usesOnlyAllowedModels`, shape-checked at `:379-386` via `isQualifiedModel`. No agent frontmatter has a `budget:` key.

**The only real per-slice numbers are retrieval-context and BYTE budgets, not consumption.** `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs:76` `COMPACT_RESPONSE_LIMIT_BYTES = 16_384`; `:86-88` `ENFORCEMENT_BUDGET` (the same divided by `WIRE_OVERHEAD_FACTOR` 1.025); `:90` `CONTEXT_TOKEN_BUDGET = 2_500` (the Cortex `search_context` RAG budget, used at `:1500`); `:96` `TEST_FILE_RESERVED_BUDGET = 500` (used at `:1526`). `ENFORCEMENT_BUDGET` is enforced at `:1289` (reserving `usage` bytes), `:1325` (`fitsReleasedBudget`) and `:1299-1321` by truncating `context.text` and then `instructions`, degrading to a minimal payload with `fallback_message`. This is PAYLOAD SHAPING, not a spend ceiling.

**`usage.available` is about DELIVERED CONTEXT TOKENS, never model consumption.** `buildDeliveredTokenUsage` `neataptic-workflow-mcp.mjs:667-701`; `:675` `available = sourceIsDemonstrated && countIsMeasured`; `:691-693` `prompt_tokens` / `completion_tokens` / `total_tokens` are HARDCODED NULL; `:623-639` `resolveUnavailableReason` returns `model_consumption_unavailable` (`:194`) even when `available === true`. The JSDoc at `:645-651` states the separation explicitly.

**The telemetry verdict.** `logs/telemetry/probe-attribution-sources.json` -> `llm_token_consumption: 'unavailable'`, owner "the host agent model accounting, which this repository cannot reach". The reason mandates `available: false` + null counters, NEVER 0.

**Verdict mechanics.** `scripts/telemetry/probe-attribution-sources.mjs:231-232` is the signal vocabulary; `:694-714` `inspectModelConsumption` splits real READS (`measurements`) from DECLARATIONS — ONLY a measurement flips the verdict to `demonstrated`; `:1017` `buildModelConsumptionSignal` -> `:1032` demonstrated iff `measurements.length > 0`, otherwise `:1044` unavailable (`:1049-1056`).

**Schema declared but never populated.** `scripts/telemetry/telemetry-contract.mjs:257-266` (`usage.token_usage` key order; the model fields at `:262-264`); `write-slice-ledger.mjs:641-643` writes all three null.

**No gate enforces a token ceiling.** `scripts/agent-customization/gates/slice-ledger.gate.mjs` grep for `token|threshold|exceed|budget|limit` -> ZERO matches. `scripts/agent-customization/gates/slice-advancement.gate.mjs:34-35`, `:370` `SUB_GATE_TIMEOUT_BUDGETS` are MILLISECONDS (`scripts/agent-customization/gates/gate-timeout-budgets.mjs:175`: "2 220 000 ms (37 min) — a CEILING, not an expectation").

**What IS budgeted is wall-clock.** `.github/copilot-instructions.md:74-79` (about a 20-minute slice target, a 30-minute hard stop), `:193`, `:242`; the `routing-optimization-policy` skill's Doctrine Rule 5; `.github/FLOWS.md:1740` `timeout-minutes: 30`.

**The VS Code settings carry a ceiling that does not apply to the agents in use.** `.vscode/settings.json` declares `ollama-copilot.maxTokens: 500` and the model `glm-5.1:cloud (ollama)`, while EVERY dispatchable agent declares `minimax-m3.1-flash:cloud` (`neataptic-dispatch-mcp:list_dispatchable_agents`, 39 agents, all `minimax-m3.1-flash:cloud`). The only declared token ceiling in the repository therefore governs a model that is not the one the agents run on.

---

## 5. VSCODE — the settings audit

See the `## VS Code settings audit` section of `plans/telemetry-repair.plans.md` for the full five-table audit (local `.vscode/settings.json`, tracked `.vscode/mcp.json`, tracked root `.mcp.json`, local telemetry enablement, and the secrets audit). The additional measured facts behind that audit:

- `.gitignore:62` ignores `/.vscode/*` and `.gitignore:63` excepts ONLY `/.vscode/mcp.json`. Therefore `.vscode/settings.json` and `.vscode/tasks.json` are untracked, unreviewable and unreproducible. `.vscode/tasks.json` holds one task, `agents:routing-table:watch`.
- `.gitignore:56` ignores `logs/`; `.gitignore:52` ignores `.env`; `.gitignore:33` ignores `rag-index/data/*.sqlite`.
- `git check-ignore` confirms: `logs/telemetry/settings.json` IGNORED, `logs/telemetry/trace.jsonl` IGNORED, `.env` IGNORED, `.vscode/settings.json` IGNORED, `.vscode/mcp.json` VISIBLE, `.mcp.json` VISIBLE, `rag-index/data/turso-replica.sqlite` IGNORED, `data/mcp-session-override.json` VISIBLE.
- The root `.mcp.json` binds `neataptic-workflow-mcp` and `neataptic-validation-mcp` to `--plan=plans/mcp-active-binding.plans.md`. `Test-Path plans/mcp-active-binding.plans.md` returns FALSE. The only `plans/*.plans.md` files on disk are `cortex-plan-first-retrieval.plans.md` and `neatracing-voxel-racer.plans.md`.
- `data/mcp-session-override.json` is `{ "plan_path": "plans/neatracing-voxel-racer.plans.md" }` and takes precedence over the declared default inside `slice-advancement.gate.mjs:248-256`.
- `node scripts/telemetry/ensure-local-telemetry.mjs --check --json` returns `{"checked":true,"changed":[],"quarantined":[],"state":"OK","canonical":true,"settings_path":"C:\\NeatapticTS\\logs\\telemetry\\settings.json","settings":{"schema_version":1,"enabled":true,"signals":{"traces":true,"metrics":true,"logs":true},"exporter":{"type":"jsonl","path":"."}},"tracked_hook_registration":{"manifest":".github/hooks/cortex-refresh.json","observer":"scripts/agent-customization/hooks/slice-usage-hook.mjs","registered":true,"complete":true,"registered_under":["PostToolUse","PostToolUseFailure"],"missing":[]}}`.
- `scripts/telemetry/ensure-local-telemetry.mjs` owns the enablement lifecycle (`:18-19` the CREATE / UPGRADE / QUARANTINE contract, `:56` `DEFAULT_SETTINGS_DIR = path.join('logs', 'telemetry')`, `:58` `SETTINGS_FILE_NAME = 'settings.json'`, `:102` the option parser, `:150-165` the desired-settings builder, `:222-232` the canonicality comparison, `:269-286` `ensureSettings`, `:347-349` the settings-dir resolution, `:395` the exports). It never writes the tracked hook manifest `.github/hooks/cortex-refresh.json`.
- `src/observability/telemetry/telemetry.local-settings.ts:236-242` resolves the sink directory against the settings file's OWN directory, so `exporter.path: "."` means `logs/telemetry/`.
