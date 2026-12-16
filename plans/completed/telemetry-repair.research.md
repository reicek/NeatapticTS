# Telemetry repair — research artifact

**Plan id:** `telemetry-repair` — **Tracker:** `plans/completed/telemetry-repair.plans.md` — **companion log:** `plans/completed/telemetry-repair.logs.md`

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

## 3. COMPACTION — the bounded, truthful extraction route for `TR-S3-compact`

**Author:** `02-researching` (Tier 1), 2026-12-02. **Act type:** read-only research. **NO production byte, NO test byte, NO log byte, NO dependency and NO mutating git command.** The target log `plans/neatracing-voxel-racer.logs.md` was **NOT** rewritten. **ONE infrastructure side effect:** the stale Cortex index entry for the plan family was rebuilt through the sanctioned `cortex-index` fixHint (`node rag-index/build-index.mjs --files=plans/telemetry-repair.plans.md` then `node rag-index/embed-index.mjs --files=plans/telemetry-repair.plans.md` — scanned 1, indexed 1, chunks 140, embedded 140). A second refresh was run over THIS artifact after the write (`node rag-index/build-index.mjs --files=plans/telemetry-repair.research.md` then `node rag-index/embed-index.mjs --files=plans/telemetry-repair.research.md` — scanned 1, indexed 1, chunks 45, embedded 45). **STRUCTURAL REPAIR (same act, 2026-12-02):** this section was first appended at the then-current end of the file, which — because the file was longer than the earlier partial read suggested — landed it BETWEEN §2's intro ("The exact loss path, line by line.") and §2's tail, orphaning that tail under `### 3.6` and mis-attributing §2's R1/R2 consequence to the compaction lane. **THE ORPHANED TAIL WAS RELOCATED BACK INTO §2** (it now sits immediately under its own intro at the head of this section) **AND THE PRE-EXISTING §3–§5 WERE RENUMBERED §4–§6**, so the section order now reads 1→6 ascending with no content left behind a heading it does not belong to.

### 3.0 Question

What is the **bounded, truthful** route by which the per-slice six-field summaries and their telemetry are obtained for the compaction of `plans/neatracing-voxel-racer.logs.md`, given that the compaction tool is a **RENDERER** that renders caller-supplied summaries verbatim and never derives them?

### 3.1 Evidence

**E1 — THE TOOL IS A RENDERER, NOT AN EXTRACTOR (measured).** `scripts/telemetry/log-compaction.mjs` takes `--log <path> --summaries <jsonPath> [--cwd <dir>]`. `compactLog({ logPath, summaries, cwd })` renders `summaries` **verbatim**; the tool never derives a summary from the log, the tracker, the dispatch records or the observation log. A grep of `scripts/` for `slice_summary|summaries` finds **NO producer** of `slice_summary:` blocks anywhere — only the gate (`slice-ledger.gate.mjs`, the READER) and the compaction (the RENDERER). **The extraction route is not implemented by anything in the repository today.** It is a deliverable of this slice, or an input prepared for it.

**E2 — THE SIX-FIELD CONTRACT (authoritative: `scripts/agent-customization/gates/slice-ledger.gate.mjs` + `scripts/telemetry/log-compaction.mjs`).** One fenced `yaml` block per slice, first line exactly `slice_summary:`, seven top-level keys = `slice_id` attribution PLUS six content fields, in a frozen order. `outcome` is an enum only (`pass | fail | partial | skipped`); `decisions` is a NON-EMPTY list of non-empty strings; `duration_ms`, `context_tokens` and `tool_executions` are each a measured NON-NEGATIVE whole number (0 ACCEPTED — "a truthful zero is a measurement and not a fabricated one") **or** `null`; `evidence` is a non-empty string or a non-empty list of non-empty strings. The counter is named **`tool_executions`, NEVER `tool_calls`**. A `null` counter MUST be named by a `decisions` entry that also states why, and that entry must carry one of the accepted unavailability markers (`unavailable, not_available, not_measurable, not_measured, not_reported, unknown, no_data`). Duplicate `slice_id` across summaries is an error; an empty summary array is an error (`no per-slice summary was supplied`). The opt-in trigger is a REAL `## Slice summaries` heading **outside every fenced code block** — and the target log carries **0** such headings today, so the heading MUST be emitted for the contract to fire at all.

**E3 — THE BOUNDED SET IS SET BY AC-03C, NOT BY THE GATE (measured).** The `slice-ledger` gate was run read-only against the racer tracker and returned: `{"pass":false, "plan_id":"neatracing-voxel-racer", "activation_marker":"OT-V2-2", "in_scope":[], "pre_existing_done":[], "failures":[{"slice_id":null,"kind":"no-done-slice-in-scope",...}], "checked":0, "verdict":"REFUSED", "summary_contract":"not-declared", "summary_blocks":0}` (EXIT 1). The racer tracker carries **ZERO** gate-DONE slices: `readTrackerSlices` (`scripts/telemetry/ledger-state.mjs:312-339`) reads ONLY `slices:` lists inside fenced YAML, and the tracker's 18 YAML `slice_id:` rows are 6 `PLANNED` + 12 `WIP`; the ANNOTATED statuses (`[DONE 2026-11-22 - ...]`, `[DONE 2026-11-28 - ...]`) do **NOT** match the gate's `isDone` regex `/\[\s*DONE\s*\]/i` (`ledger-state.mjs:350-352`). **The gate therefore DEMANDS no summary for the racer lane, and it REFUSES the racer lane with the named vacuity reason `no-done-slice-in-scope` — BEFORE AND AFTER the compaction.** The vacuity refusal is emitted OUTSIDE the summary opt-in branch (`slice-ledger.gate.mjs:809-818`), so it fires either way. **THE GATE IS NOT THE ACCEPTANCE AUTHORITY FOR THE RACER LANE.**

**E4 — BUT THE GATE STILL CONSTRAINS THE SUMMARY NAMES.** `checkSummaries` (`slice-ledger.gate.mjs:637-712`) refuses a summary naming a slice the tracker does not carry — `unknown-summary-slice`. The tracker's YAML-carried slice ids are exactly **EIGHT**: `P5-S30-repin`, `P5-S30-red`, `P5-S30-damping`, `P5-S30-slip`, `P5-S30-green`, `P5-S30A-crossing-rebase`, `P5-S27A-green`, `P5-S27A-overlay`. **`P5-S27A-red` (DONE 2026-11-28, 346 recorded tool executions) and the degenerate id `11` (1,177 recorded tool executions) are NOT CARRIED** — naming either in a summary adds an `unknown-summary-slice` refusal.

**E5 — THE TELEMETRY SOURCES AND WHAT EACH CAN MEASURE.** `logs/slice-ledger/tool-executions.jsonl` — **23,694 valid observations, 41 distinct slice_ids, 0 unparsable lines.** An observation record carries **EXACTLY FIVE KEYS: `seq`, `slice_id`, `session_key`, `bucket`, `outcome`** — **NO TIMESTAMP, NO DURATION, NO TOKEN COUNT.** ⇒ the observation log can measure `tool_executions` and NOTHING ELSE. A row counts only when it carries a string `slice_id`, a string `session_key`, a string `bucket` and an `outcome` in `{completed, failed}` — a line count would not be an execution count. `logs/slice-ledger/dispatch/<plan-stem>__<slice-id>.json` — 17 records carrying `plan_id`, `slice_id`, `context_tokens_delivered`, `dispatch_seq`, `started_monotonic_ns`. **ALL FIVE RACER RECORDS CARRY `context_tokens_delivered: null`** while the live `telemetry-repair__TR-S3-compact.json` carries `4987` — the racer lane's dispatches PRE-DATE the corpus-route fix, so the delivered-token counter was never captured for them.

**E6 — THE MEASURED RACER TELEMETRY (observation log, counted per the E5 rule).**

| `slice_id` | observations | sessions | failed | buckets other/exec/edit/search/read | `dispatch_seq` | observation `seq` range | `context_tokens_delivered` |
|---|---|---|---|---|---|---|---|
| `P5-S30-repin` | **813** | 19 | 24 | 116 / 167 / 67 / 254 / 209 | 6,843 | 3,485..7,021 | `null` |
| `P5-S27A-red` | **346** | 4 | 13 | 33 / 33 / 21 / 128 / 131 | 3,922 | 3,734..4,079 | `null` |
| `P5-S27A-overlay` | **898** | 17 | 24 | 116 / 147 / 84 / 300 / 251 | 4,873 | 4,080..4,977 | `null` |
| `P5-S27A-green` | **1,321** | 27 | 55 | 187 / 223 / 105 / 390 / 416 | 6,284 | 4,978..6,573 | `null` |
| `11` | **1,177** | 16 | 21 | 145 / 298 / 169 / 283 / 282 | 2,345 | 1,556..3,092 | `null` |

**E7 — `duration_ms` IS NOT MEASURABLE FOR THE RACER LANE (measured).** Three independent facts: (i) the observation log carries **no timestamp**; (ii) the dispatch record carries a monotonic **BASE** and **no END**; (iii) **the bases are not on one comparable clock** — ordered by the observation `seq` (chronological) the slices are `11` [1,556..3,092] → `P5-S30-repin` [3,485..7,021] → `P5-S27A-red` [3,734..4,079] → `P5-S27A-overlay` [4,080..4,977] → `P5-S27A-green` [4,978..6,573], while their bases ascend `P5-S27A-red` 4,166.61 s → `P5-S27A-overlay` 26,878.41 s → `P5-S27A-green` 33,699.45 s → `P5-S30-repin` 39,131.63 s → `11` 672,195.73 s — **the two orders are unrelated.** This is the same re-stamp drift the `TR-S6-duration-green` closure recorded as "LAST-RE-STAMP-SCOPED" vs "PRESERVED-BASE-SCOPED". **There is no honest per-slice duration to report.** The house writer computes `process.hrtime.bigint() - base` (`scripts/telemetry/write-slice-ledger.mjs:804`) and NULLs a negative delta with the reason token `negative_monotonic_delta` (`:157`), and NULLs a missing base with `dispatch_record_without_monotonic_base` (`:150`).

**E8 — THE FORBIDDEN-TOKEN TRAP IN THE SUPPLIED SUMMARIES.** The tool scans the **RENDERED** output for `sha256, sha1, md5, digest, tool_calls, TR-S1-red` (case-insensitive) plus a bare 32–64 hex run (`HEX_DIGEST_PATTERN`). Therefore (a) **the supplied summaries must NOT quote the stale pointer token `TR-S1-red` in any decision or evidence field** — the removal is achieved BY the compaction, not by quoting the pointer; (b) the counter must be named `tool_executions`, never `tool_calls`; (c) **no evidence pointer may carry a full 40-hex commit SHA** — a `path:line` pointer is the safe form.

**E9 — THE COMMIT PRECONDITION, MEASURED AT THE MOMENT OF USE (2026-12-02).** `git --no-pager log --oneline -1 -- plans/neatracing-voxel-racer.logs.md` → `7f22d220 step-06`. `git --no-pager diff --numstat -- plans/neatracing-voxel-racer.logs.md` → **EMPTY** ⇒ zero uncommitted lines ⇒ `measureUncommittedLines` is measurable with zero uncommitted lines and **the refusal path does NOT fire**. `git status --porcelain -- plans/ scripts/` lists **EIGHT** entries (4 modified plans incl. `plans/telemetry-repair.plans.md`, 2 modified MCP scripts, and the 2 UNTRACKED `scripts/telemetry/log-compaction*.mjs`). **THE AC-03B SENTENCE "`git status --porcelain -- plans/ scripts/` IS CLEAN" IS NOW FALSE AND MUST NOT BE RE-QUOTED AS CLEAN.** **THE COUNT GREW FROM EIGHT TO NINE AFTER THIS RESEARCH ACT ITSELF EDITED `plans/telemetry-repair.research.md`; THE TARGET LOG'S OWN PER-FILE CLEANLINESS IS THE ONLY LOAD-BEARING FACT.** The refusal path is per-FILE (`measureUncommittedLines({ cwd, logPath })` inspects only the target log), so the dirty neighbours do not block the compaction — but the AC's stated evidence is stale.

**E10 — THE TOOL AND ITS TEST ALREADY EXIST; THE AC PREMISE IS STALE.** `scripts/telemetry/log-compaction.mjs` (36.9 KB) and `scripts/telemetry/log-compaction.test.mjs` (49.0 KB) are on disk and **UNTRACKED**. AC-03B's "THIS SLICE CREATES THE TOOL AND ITS TEST, WHICH DO NOT EXIST YET" is **factually stale**: the slice is an **EDIT**, not a creation, and the implementer must not attempt a create. The test drives the tool against a throwaway git repo — the 11.6 MB target is never an input to the test.

**E11 — THE TRACKER'S POINTERS INTO THE LOG DANGLE AFTER THE COMPACTION.** The racer tracker points into the log by batch number: **TEN** verified log batches (**164, 166, 167, 168, 169, 179, 183, 186, 188, 189**) — the scope that reproduces exactly under every counting rule tried; the pointer-occurrence totals (the raw `batch N` token count, the `evidence batch N` / `logs evidence batch` form split, and the 39 / 14 split) are contested and are not carried (superseded 2026-12-03 by resolved decision #29, the `B-F1-NUM` resolution) (the archive pointers for Steps 27 / 27A / 28 / 29 and the compressed packets). The compaction replaces the whole narrative body and keeps **NO raw archive**, so **every one of those pointers becomes dangling**. `plans/neatracing-voxel-racer.plans.md` is **NOT** in `files_to_change` ⇒ this slice cannot repair them.

**E12 — THE COMPACTION IS DELIBERATELY LOSSY AND THE RESUME PATH IS THE BOUND.** The tracker's Phase-5 step map (`:276`) reads: Step 27 `[DONE]` (archived at logs evidence batch 179), Step 27A `[DONE 2026-11-28 - 05-green-testing GREEN: OK]` (batch 189; all three slices `P5-S27A-red`, `P5-S27A-overlay`, `P5-S27A-green` `[DONE]`), Step 28 `[DONE]` (batch 183), Step 29 `[DONE]` (batch 186), **Step 30 `[WIP]`, ACTIVE slice `P5-S30-repin`** whose independent verdict **REMAINS BLOCKED** (B-1 the scope / legacy-floor collision, B-2 the AI-channel authority) and is **NOT cleared**, Step 30A `[PLANNED]`, **Step 31 (traction law, AC-111) `[PLANNED]`**, **Step 32 (docs-regen packet, 06-documenting) `[PLANNED]`**. The log's own operative-state record (`:43693`) carries `activePhase: 5 [WIP]`, `activeStep: 30 [WIP]`, `activeSlice: P5-S30-repin [WIP]`.

### 3.2 Decision

**D1 — THE BOUNDED SLICE SET IS THE EIGHT TRACKER-CARRIED IDS.** Not the 276 distinct `slice_id` values the log narrative mentions, and not the gate's (empty) in-scope set.

| `slice_id` | recorded verdict → `outcome` | `tool_executions` | `duration_ms` | `context_tokens` |
|---|---|---|---|---|
| `P5-S30-repin` | ACTIVE slice of Step 30; independent verdict **BLOCKED** (B-1, B-2), NOT cleared ⇒ `partial` | **813** | `null` | `null` |
| `P5-S30-red` | `[DONE 2026-11-22 - 03-red-testing (Tier 1) RED AUTHORED]` ⇒ `pass` | `null` | `null` | `null` |
| `P5-S30-damping` | `[DONE 2026-11-22 - 05-green-testing GREEN]` ⇒ `pass` | `null` | `null` | `null` |
| `P5-S30-slip` | `[PLANNED]`, never dispatched ⇒ `skipped` | `null` | `null` | `null` |
| `P5-S30-green` | `[PLANNED]`, never dispatched ⇒ `skipped` | `null` | `null` | `null` |
| `P5-S30A-crossing-rebase` | `[PLANNED]`, never dispatched ⇒ `skipped` | `null` | `null` | `null` |
| `P5-S27A-overlay` | DONE 2026-11-28, two Tier-3 APPROVE ⇒ `pass` | **898** | `null` | `null` |
| `P5-S27A-green` | DONE 2026-11-28, `GREEN: OK`, `BLOCKERS: NONE` ⇒ `pass` | **1,321** | `null` | `null` |

**Why each of the three excluded sets is excluded, measured, not assumed.** (i) **The 276-id set is excluded on truthfulness**: of the racer-shaped ids only **FOUR** (`P5-S30-repin`, `P5-S27A-red`, `P5-S27A-overlay`, `P5-S27A-green`) plus the degenerate `11` carry ANY telemetry; the remaining ~272 have none, so a six-field summary for them would require a fabricated `outcome`, `decisions` and `evidence`. (ii) **The gate's in-scope set is empty** (E3) and therefore cannot bound anything. (iii) **`P5-S27A-red` and `11` are excluded on `unknown-summary-slice`** (E4); their 346 and 1,177 recorded executions are **disclosed losses**, and they are NOT compensated for by carrying another slice's counter. **The tie-break for `outcome`** is the house source-of-truth order (runtime/validation > static code > comments/docs > external): a slice's **recorded verdict in the tracker's current-state prose** wins over the older YAML packet's `status:` field — which is why `P5-S27A-green` and `P5-S27A-overlay` are `pass` although their YAML `status:` still reads a bare `WIP`. The tracker-internal inconsistency (prose `[DONE]` vs YAML `WIP`) is itself a finding and is disclosed here.

**D2 — THE TRUTHFUL FIELD ROUTE (per field, per source).**

| field | source | rule |
|---|---|---|
| `slice_id` | the tracker's YAML `slices:` entry | one of the eight ids of D1 |
| `outcome` | the recorded verdict (tracker current-state prose / YAML `status:`) | enum only; `partial` for the BLOCKED `P5-S30-repin` verdict, `skipped` for the never-dispatched `[PLANNED]` slices |
| `decisions` | the recorded decisions + the null-counter reasons | NON-EMPTY; **must** name `duration_ms` and `context_tokens` and say why, carrying an accepted unavailability marker |
| `duration_ms` | **NO DURABLE SOURCE** (E7) | **`null` + a named unavailability decision** |
| `context_tokens` | the dispatch record's `context_tokens_delivered` | **`null` for every racer slice** (measured) + a named unavailability decision naming the corpus-route cause |
| `tool_executions` | `logs/slice-ledger/tool-executions.jsonl`, counted per the E5 rule | **measured** for the three covered ids of D1 (813 / 898 / 1,321); `null` + a named unavailability decision for the five with no observation row |
| `evidence` | durable pointers only | `path:line` pointers and durable file paths — **never a 40-hex commit SHA** (E8) |

**The two fabrications that the route exists to prevent** (both are the failure mode the Phase-2 research already named once, in §1 above, for `duration_ms: 250`): writing **`0`** for an unavailable counter (0 is a MEASURED zero, not a null), and copying the live **`4987`** of the `TR-S3-compact` dispatch record into a racer slice (that is **another slice's** counter). Every null counter is `null` WITH a named reason.

**D3 — THE PRODUCER ROUTE: THE SUMMARIES JSON IS AN INPUT, NOT A DELIVERABLE.** `files_to_change` names exactly three paths — `scripts/telemetry/log-compaction.mjs`, `scripts/telemetry/log-compaction.test.mjs`, `plans/neatracing-voxel-racer.logs.md` — and **NO path for a producer or for a summaries artifact**. The tool accepts `--summaries <jsonPath>` from ANY path. ⇒ **The bounded route writes the summaries JSON to a throwaway path (e.g. under `tmp/`), invokes the tool with it, and commits only the compacted log.** No plan re-cut is required and the tool stays a pure renderer. The recipe and every measured value are recorded in THIS artifact, so the extraction is re-derivable without a tracked producer.

**D4 — THE BOUNDARIES AC-03C NAMES MUST RIDE IN A SUMMARY FIELD, BECAUSE STEPS 31 AND 32 HAVE NO SLICES.** The tracker's Phase-5 step map (`:276`) names Steps 30, 30A, 31 and 32, and the tracker carries Steps 31 and 32 only as step-level entries (`:328-329`) with **NO slice list**. ⇒ **Steps 31 and 32 CANNOT BE SUMMARIES.** AC-03C asks that every paused-step boundary "remains RECOVERABLE **from a summary field**" — not that each boundary has a summary. They therefore ride in the **`decisions` of the `P5-S30-repin` summary** (the ACTIVE slice), which must carry: Step 30 `[WIP]` with `P5-S30-repin` as its ACTIVE slice and its independent verdict **BLOCKED** (B-1, B-2) and **NOT cleared**; Step 30A `[PLANNED]` behind the Step-30 dependency; Step 31 (traction law, AC-111) `[PLANNED]`; Step 32 (docs-regen packet, 06-documenting) `[PLANNED]`; and the pointer to the tracker's step map and to the log's operative-state record. Its `evidence` must point at `plans/neatracing-voxel-racer.plans.md:276` and `plans/neatracing-voxel-racer.logs.md:43693`.

**D5 — THE STALE POINTER REMOVAL MUST NOT DELETE THE BOUNDARY.** The two `TR-S1-red` occurrences sit at `plans/neatracing-voxel-racer.logs.md:46475` and `:46485`, in the closing K-record block (file EOF = line 46,488). They are a **cross-lane pointer to the telemetry-repair lane's own Step 01** — NOT part of the racer resume path, and NOT one of the AC-03C boundaries. The compaction removes the whole narrative body, so both occurrences disappear WITH the body; **no targeted edit is needed and none is authorized** — the log is the tool's output, and this research pass did not touch it. The summarizer must not re-introduce the token inside a `decisions` or `evidence` field (E8).

**D6 — ORDER OF OPERATIONS FOR THE IMPLEMENTER.** (1) Freeze the summaries JSON (the eight ids of D1, the values of D2). (2) Re-measure the commit precondition at the moment of use — `git --no-pager diff --numstat -- plans/neatracing-voxel-racer.logs.md` must still be empty, and the refusal path must still be re-provable by the test, not merely believed. (3) Run the tool with `--log plans/neatracing-voxel-racer.logs.md --summaries <throwaway>.json`. (4) A refusal writes **NO BYTE**; a success writes the compacted log and reports the byte/line accounting. (5) The `## Slice summaries` heading is emitted by the tool — the summary-contract opt-in depends on it.

### 3.3 Risks

- **R1 (HIGH) — THE GATE IS NOT THE ACCEPTANCE AUTHORITY FOR THE RACER LANE AND IT REFUSES THE RACER PLAN WITH `no-done-slice-in-scope` BOTH BEFORE AND AFTER THE COMPACTION** (E3). Any handoff, closure record or TR-S3-green evidence line that claims "the `slice-ledger` gate is green for the racer lane" is **FALSE**. The acceptance authority for the racer compaction is AC-03B / AC-03C plus the tool's own report.
- **R2 (HIGH) — TWO OF THE THREE COUNTERS ARE `null` FOR EVERY RACER SLICE.** `context_tokens` is null because the dispatch record never captured it (E5); `duration_ms` is null because no durable end stamp exists and the bases are not on one comparable clock (E7). Each null MUST be named by a `decisions` entry carrying an accepted unavailability marker. The two tempting fabrications — `0`, and the live `4987` — are explicitly ruled out by D2.
- **R3 (MEDIUM) — `unknown-summary-slice`.** Naming `P5-S27A-red` or `11` in a summary adds a gate refusal. Excluding them loses 346 and 1,177 recorded executions from the compacted log; the loss is DISCLOSED (this artifact + the TR-S3-green slice summary), never compensated by moving another slice's counter.
- **R4 (MEDIUM) — THE TEN VERIFIED TRACKER→LOG BATCH POINTERS DANGLE AFTER THE COMPACTION** (E11) and the tracker is outside this slice's write set. Disclosure owed to the plan owner; a follow-up slice may be owed.
- **R5 (MEDIUM) — THE SUMMARIES JSON IS A THROWAWAY INPUT** (D3). If it is not committed, the compacted log's numbers are re-derivable only from this artifact plus each summary's `evidence` pointers. Mitigation: every `evidence` entry is a `path:line` or a durable file path.
- **R6 (MEDIUM) — THE FORBIDDEN-TOKEN SCAN RUNS ON THE RENDERED OUTPUT** (E8), so a single offending token in any supplied field refuses the WHOLE compaction with zero bytes written. The highest-risk tokens are `TR-S1-red` (a pointer the summarizer may feel obliged to quote) and a 40-hex commit SHA.
- **R7 (LOW) — TWO STALE AC CLAIMS.** AC-03B's "the tool and its test DO NOT EXIST YET" is false (E10) and its "`git status --porcelain -- plans/ scripts/` IS CLEAN" is false — eight entries at the measurement point, nine after this research act's own artifact edit (E9). The implementer must not attempt a create and must not re-quote a clean tree.
- **R8 (LOW) — CORTEX DOES NOT INDEX `scripts/**/*.mjs`.** Both scouts independently hit `load_document` → "Document not found" for the script paths, so native `grep`/`view` was used as the documented fallback. The RAG coverage gap over the `scripts/` tree is reported here for the next index-rebuild owner.
- **R9 (LOW) — `tool_executions` IS SLICE-ID-SCOPED LIFETIME, NOT DISPATCH-WINDOW-SCOPED** (the house finding recorded in the `TR-S6-duration-green` closure). The number is truthful; the SCOPE must be stated in the decision rather than left to the reader.
- **R10 (LOW) — THE DISPATCH `seq` WINDOW IS NOT A TIME WINDOW.** Each racer slice's `dispatch_seq` falls inside its own observation `seq` range (measured: `11` 2,345 ∈ [1,556..3,092]; `P5-S27A-red` 3,922 ∈ [3,734..4,079]; `P5-S27A-overlay` 4,873 ∈ [4,080..4,977]; `P5-S27A-green` 6,284 ∈ [4,978..6,573]; `P5-S30-repin` 6,843 ∈ [3,485..7,021]), which is the evidence that the observation log SPANS the dispatch — but `seq` carries no clock, so it cannot stand in for a duration.

### 3.4 Open questions for the plan owner (NOT resolved unilaterally)

1. **Is the eight-id bounded set of D1 accepted**, or must `P5-S27A-red` be included at the cost of one `unknown-summary-slice` refusal?
2. **Should a tracked producer (`scripts/telemetry/log-compaction-summaries.mjs`) be added to `files_to_change`** for reproducibility, or is the throwaway-input route of D3 accepted? A tracked producer would need a plan re-cut; the throwaway route needs none.
3. **Who owns the dangling tracker→log batch pointers** (R4)? The tracker is outside this slice's write set, so this cannot be closed inside `TR-S3-compact`.
4. **Are Steps 31 and 32 acceptable as `decisions` content of the `P5-S30-repin` summary** (D4), given that they carry no slices at all — or must the Phase-5 step map be re-cut so that each boundary owns a slice?

### 3.5 Delegation record — the `TR-S3-compact` research pass (2026-12-02)

| Scout | Agent type | Tier | Dispatch packet | Outcome |
|---|---|---|---|---|
| `boundary-mapper` | `boundary-mapper` | 3 | valid, 494 chars, `moderate` | SUCCESS — the measured region map of the 11,635,036-byte / 46,488-line target log: 403 fences (380×3, 21×4, 2×5 backticks), 544 anchored `slice_id` rows across 22 parent paths, **276 distinct slice ids**, 0 `## Slice summaries` headings, 0 `slice_summary:` blocks, and the **exactly TWO** `TR-S1-red` occurrences at `:46475` and `:46485` |
| `implementation-pattern-scout` | `implementation-pattern-scout` | 3 | valid after ONE length rejection (584 > 500 → shortened to ~430) | SUCCESS — the house pattern map, the six-field contract, the refusal shape, the JSON shape and the test conventions |
| `learning-event-capturer` | `learning-event-capturer` | 4 | valid after ONE length rejection (563 > 200 → re-issued at `moderate`, 500-char budget) | SUCCESS — two append-only reusable learning events written to `.github/ai-learning/learning-log.jsonl` (lines 28924–28925): (1) `agent-system-gap` — `workflow-update-sync.mjs` emits a **FALSE** `phase-complete` verdict (recorded `ok/pass = true`) when its "next planned step" lookup is an exact-next-NUMBER match that returns `null` once a phase's later steps are already `[DONE]`; (2) `routing-update` — `build_dispatch_packet` has no `{from:1,to:1}` edge, so the only legal route is **Agent Zero (T0) → `04-implementing` (T1) → `implementation-executor` (T2)** |

Both packets were built through `neataptic-dispatch-mcp:build_dispatch_packet` and accepted (`dispatch_allowed: true`). The first attempt at the `implementation-pattern-scout` packet was **REJECTED for prompt length** (584 chars against the 500-char `moderate` budget) and was re-issued shorter. Both scouts independently reported that `scripts/**/*.mjs` is outside the Cortex corpus and fell back to native inspection — the RAG gap recorded as R8.

**THE HANDOFF ROUTE, MEASURED (this act).** `neataptic-dispatch-mcp:build_dispatch_packet` with `caller_tier: 1` and `target_agent: 04-implementing` was **REJECTED** (`dispatch_allowed: false`) with the reason *"Delegation from Tier 1 to Tier 1 is not allowed because delegation must be downward; the target tier must be greater than the caller tier."* — **`04-implementing` IS A TIER-1 AGENT AND THEREFORE CANNOT BE DISPATCHED BY A TIER-1 ORCHESTRATOR.** The handoff is consequently **expressed to the caller (Agent Zero)**, which owns the Tier-0 → Tier-1 edge. The validated downward path for the implementation work itself was confirmed by a packet build that returned `dispatch_allowed: true` against **`implementation-executor` (TIER 2)**, so the executable route is **Agent Zero (T0) → `04-implementing` (T1) → `implementation-executor` (T2)**. **NO IMPLEMENTATION WAS DISPATCHED BY THIS ACT:** the implementation phase is out of scope for `02-researching`, and it is blocked on the four open questions of §3.4 — **Q1 (the bounded eight-id set) MUST BE ANSWERED FIRST.**

### 3.6 THE STALE-AC CORRECTION (for the implementer, in one place)

- `scripts/telemetry/log-compaction.mjs` **EXISTS** (36.9 KB, untracked) — the slice is an **EDIT**, not a creation. Do not attempt a create.
- `scripts/telemetry/log-compaction.test.mjs` **EXISTS** (49.0 KB, untracked) and already drives the tool against a throwaway git repo.
- `git status --porcelain -- plans/ scripts/` lists **8** entries at the measurement point (**9** after this research act's own artifact edit), NOT zero. The target log itself is clean vs `7f22d220 step-06` — which is the only thing the tool's per-file refusal measurement inspects.
- The tool is a **renderer**: without a supplied `--summaries` JSON it has nothing truthful to render, and **no producer of `slice_summary:` blocks exists anywhere in `scripts/`**.

---

### 3.7 THE RESOLVED DECISIONS (Q1–Q4) — 2026-12-02, the `01-planning` (Tier 1) decision pass

**THIS PASS RESOLVED THE FOUR OPEN QUESTIONS OF §3.4. IT CHANGED NO PRODUCTION BYTE, NO TEST BYTE AND NO LOG BYTE: `plans/neatracing-voxel-racer.logs.md` IS STILL 11 635 036 BYTES / 46 488 LINES, IT STILL CARRIES ZERO `## Slice summaries` HEADINGS, ZERO `slice_summary:` BLOCKS AND EXACTLY TWO `TR-S1-red` OCCURRENCES (`:46475`, `:46485`). THE COMPACTION ITSELF IS `TR-S3-green`'s DELIVERABLE AND WAS NOT RUN.**

**THE FOUR ANSWERS, ONE LINE EACH.** **THE PLAN-SIDE DURABLE RECORD OF THESE FOUR ANSWERS IS `plans/completed/telemetry-repair.plans.md` `## Resolved decisions` #24 (Q1), #25 (Q2), #26 (Q3) AND #27 (Q4), AND THE SAME FOUR NUMBERS ARE MARKED IN PLACE AGAINST THE ORIGINAL QUESTION TEXT IN THAT PLAN's STEP-03 PACKET.**

- **Q1 → THE BOUNDED SET IS **SIX** SLICE IDS, NOT EIGHT.** The eight-id set of D1 is OVER-SCOPED BY TWO, AND BOTH OF THE TWO IT ADDS COST AN `unknown-summary-slice` REFUSAL. PROVEN AGAINST THE REAL GATE, NOT ASSERTED.
- **Q2 → THE THROWAWAY-INPUT ROUTE (D3) IS ACCEPTED.** NO TRACKED PRODUCER, NO PLAN RE-CUT, THE TOOL STAYS A PURE RENDERER.
- **Q3 → THE DANGLING POINTERS ARE OWED TO THE RACER TRACKER's OWN LANE.** THEY CANNOT BE CLOSED INSIDE `TR-S3-compact` (THE TRACKER IS OUTSIDE `files_to_change`), AND THE DISCLOSURE IS RECORDED IN TWO PLACES NOW AND OWED IN A THIRD.
- **Q4 → STEPS 31 AND 32 RIDE IN THE `decisions` OF THE `P5-S30-repin` SUMMARY (D4).** NO PHASE-5 STEP-MAP RE-CUT, NO INVENTED SLICES.

#### 3.7.0 TWO MEASUREMENT CORRECTIONS THAT ANSWER Q1 AND Q3

**E4 IS CORRECTED — THE RACER TRACKER CARRIES **SIX** SLICE IDS UNDER `slices:` LISTS, NOT EIGHT.** THE RESEARCH's E4 READ "EIGHT YAML-CARRIED IDS". THE AUTHORITATIVE READER IS THE GATE's OWN — `readTrackerSlices` (`scripts/telemetry/ledger-state.mjs:312-339`), WHICH `slice-ledger.gate.mjs:771` USES AND WHOSE RESULT IS FED STRAIGHT INTO `checkSummaries` (`slice-ledger.gate.mjs:660-666`) AS `trackerSliceIds`. MEASURED BY RUNNING THAT READER OVER THE RACER TRACKER, THE TRACKER CARRIES EXACTLY **SIX**: `P5-S30-red`, `P5-S30-damping`, `P5-S30-repin`, `P5-S30-slip`, `P5-S30-green`, `P5-S30A-crossing-rebase` — FIVE IN THE STEP-30 PACKET (`plans/neatracing-voxel-racer.plans.md:530`, `:553`, `:578`, `:597`, `:616`) AND ONE IN THE STEP-30A PACKET (`:729`).

**WHY THE RESEARCH's EIGHT IS WRONG — IT IS A SHAPE CONFUSION, MEASURED, NOT GUESSED.** THE TRACKER HAS **11 FENCED BLOCKS** AND **ZERO** OF THEM FAIL TO PARSE, SO NOTHING WAS SILENTLY DROPPED. **TWO** BLOCKS CARRY A `slices:` LIST (THE STEP-30 AND STEP-30A PACKETS). THE OTHER **NINE** ARE NOT STEP PACKETS: THE EIGHT `PlanUpdate:` BLOCKS ARE **PLAN-UPDATE STATUS RECORDS** (`PlanUpdate: { plan, step, slice_id, status, status_owner, lane, green_light, token_flips, files_changed, next_boundary }`), AND THE PHASE-LEVEL BLOCK CARRIES `placeholder_steps`. THE UNIVERSE OF `slices[]` IDS IS EXACTLY THE SIX ABOVE. `P5-S27A-green` APPEARS IN THE FENCED BLOCKS ONLY AS A `PlanUpdate:` RECORD (`slice_id:` at `:886`, `:990`, `:1115`, `:1192`) AND AS A `closed_slice:` STRING (`:884`-AREA); `P5-S27A-overlay` APPEARS ONLY AS **PROSE** INSIDE `PlanUpdate:` BODIES (`:1252` IS ITS `slice_id:` ROW, BUT NO `slices:` LIST NAMES IT) AND AS A `does_not_authorize:` MENTION; `P5-S27A-red` APPEARS IN THE FENCED BLOCKS ONLY AS PROSE (`does_not_authorize:` AND `tdd_sequence:` MENTIONS) AND IS IN NO `slice_id:` ROW AT ALL. **THE TRACKER's OWN CONTRACT AGREES WITH THE READER, NOT WITH E4:** `AC-PLN-012` (`plans/neatracing-voxel-racer.plans.md:317`) SAYS THE PHASE CARRIES **EIGHT BOUNDED STEPS** (STEPS 27..32 PLUS 27A PLUS 30A) — **EIGHT STEPS, NOT EIGHT SLICES**, AND IT SEPARATELY COUNTS SLICES PER STEP ("Step 27A has THREE slices and Step 30A has ONE"). **THE RESEARCH's EIGHT-ID SET IS THE RESEARCH's ATTEMPT TO NAME THE SLICE-BEARING SUBSET OF THOSE EIGHT STEPS, AND IT PICKED THE WRONG SUBSET.**

**E11 IS CORRECTED — THE SCOPE IS THE TEN VERIFIED LOG BATCHES, AND THE POINTER-OCCURRENCE TOTALS ARE CONTESTED AND NOT CARRIED (SUPERSEDED 2026-12-03 BY RESOLVED DECISION #29, THE `B-F1-NUM` RESOLUTION).** MEASURED OVER `plans/neatracing-voxel-racer.plans.md`: THE POINTER SCOPE IS THE **10** DISTINCT LOG BATCHES (**164, 166, 167, 168, 169, 179, 183, 186, 188, 189**), WHICH REPRODUCES EXACTLY UNDER EVERY COUNTING RULE TRIED. THE OCCURRENCE FIGURES THAT THIS PARAGRAPH ORIGINALLY CARRIED — THE **53** RAW `batch` TOKENS, THE **39** POINTER OCCURRENCES, THE **14** HISTORICAL SELF-REFERENCES, AND THE **50** / **9** FORM SPLIT AT §3.1 E11 — ARE **DROPPED, NOT CORRECTED TO A NEW TOTAL**: `53 = 39 + 14` REPRODUCES ONLY UNDER A CASE-SENSITIVE LOWERCASE SUBSTRING RULE, WHILE `50` AND `9` COME FROM A CASE-INSENSITIVE RULE UNDER WHICH `9` IS A **SUBSET** OF `50` AND THE THIRD POINTER FORM `logs batch N` IS COUNTED BY **NEITHER**, SO NO SINGLE RULE MAKES BOTH SITES TRUE OF THE SAME BYTES AND NO ARTIFACT IN THIS PAIR EVER STATED A RULE. THE "NAME NO LOG LOCATION" LABEL ON THE NON-POINTER TOKENS IS ITSELF **FALSE**: 3 OF THEM (`batches 180-189` ×2 AND `evidence_batch: 189`) NAME THE **LIVE** LOG BATCH 189, AND ONE (`tracker edit batch`) NAMES NO BATCH AT ALL. ANY OCCURRENCE FIGURE MUST THEREFORE BE RE-MEASURED AT THE MOMENT OF USE AND NEVER CARRIED FORWARD. ALL TEN BATCHES EXIST IN THE LOG TODAY (5 OF THE 10 AS `# ===== EVIDENCE BATCH N` HEADINGS — 179, 183, 186, 188, 189 — AND THE OTHER 5 AS INLINE MENTIONS ONLY), SO ALL TEN LOSE THEIR TARGET WHEN THE BODY IS REWRITTEN. RE-MEASURED READ-ONLY ON 2026-12-03: THE RACER TRACKER IS CLEAN AGAINST HEAD `7f22d220` (LAST WRITE 2026-12-01 10:00:24), i.e. UNCHANGED SINCE BEFORE THE 2026-12-02 RESEARCH PASS THAT ORIGINATED THE FIGURES — NOTHING HAD DRIFTED, THE FIGURES SIMPLY NEVER AGREED ACROSS SITES.

#### 3.7.1 Q1 — RESOLVED: THE BOUNDED SET IS SIX SLICE IDS, NOT EIGHT

**THE ANSWER: THE SET IS EXACTLY THE SIX IDS THE RACER TRACKER CARRIES UNDER `slices:` LISTS.** `P5-S27A-red` (346 OBSERVATION ROWS), `P5-S27A-green` (1 321), `P5-S27A-overlay` (898) AND THE NON-TRACKER ID `11` (1 177) ARE **ALL** EXCLUDED.

**THE CORRECTION TO THE RESEARCH's Q1 FRAMING IS THE POINT.** §3.4 Q1 ASKED WHETHER THE EIGHT-ID SET OF D1 IS ACCEPTED "OR MUST `P5-S27A-red` BE INCLUDED AT THE COST OF ONE `unknown-summary-slice` REFUSAL" — AND R3 SAID THAT NAMING **`P5-S27A-red` OR `11`** COSTS A REFUSAL. **THAT IS UNDER-COUNTED BY TWO. NAMING `P5-S27A-green` OR `P5-S27A-overlay` COSTS A REFUSAL AS WELL, BECAUSE NEITHER IS CARRIED UNDER `slices:` EITHER — THEY ARE `PlanUpdate:` STATUS RECORDS AND PROSE, AND THE GATE READS ONLY `slices:` LISTS.** THE TWO IDS WITH THE **LARGEST** MEASURED EXECUTION COUNTS IN THE WHOLE OBSERVATION LEDGER (1 321 AND 898 — 2 219 ROWS, **9.3 %** OF ALL 23 914 ROWS) ARE AMONG THE EXCLUDED.

**THIS WAS PROVEN AGAINST THE REAL GATE, NOT REASONED ABOUT.** THE SIX-SET AND THE EIGHT-SET WERE BOTH RENDERED BY THE REAL TOOL (`scripts/telemetry/log-compaction.mjs`, `compactLog`) INTO TWO THROWAWAY SANDBOXES BUILT THE WAY THE TOOL's OWN TEST BUILDS THEM (`mkdtempSync` + `git init`/`add`/`commit`; `scripts/telemetry/log-compaction.test.mjs:531-551`), AND BOTH OUTPUTS WERE THEN READ BY THE **REAL** GATE:

```text
SIX-SET  → {"pass":false, "in_scope":[], "failures":[{"kind":"no-done-slice-in-scope"}],
            "summary_contract":"enforced", "summary_blocks":6, "summaries_checked":0}
EIGHT-SET→ {"pass":false, "in_scope":[], "failures":[{"kind":"no-done-slice-in-scope"},
            {"slice_id":"P5-S27A-green","kind":"unknown-summary-slice"},
            {"slice_id":"P5-S27A-overlay","kind":"unknown-summary-slice"}],
            "summary_contract":"enforced", "summary_blocks":8, "summaries_checked":0}
```

**THE SIX-SET CARRIES **ZERO** `unknown-summary-slice` FAILURES. THE EIGHT-SET CARRIES **TWO** — ONE FOR EACH OF THE TWO IDS D1 ADDED.** BOTH SETS REFUSE ON THE **SAME** PRE-EXISTING VACUITY FAILURE (`no-done-slice-in-scope`), WHICH IS R1: THE GATE IS NOT THE ACCEPTANCE AUTHORITY FOR THE RACER LANE AND IT REFUSED THE RACER PLAN WITH THAT SAME REASON **BEFORE** ANY COMPACTION.

**THE DISCLOSED LOSS IS RECORDED, NEVER COMPENSATED.** EXCLUDING THE FOUR IDS REMOVES **3 742** OF THE **23 914** OBSERVED EXECUTIONS (**15.6 %**) FROM THE COMPACTED LOG — `P5-S27A-green` 1 321, `11` 1 177, `P5-S27A-overlay` 898, `P5-S27A-red` 346 — AND **NO OTHER SLICE's COUNTER IS INFLATED TO COVER THE GAP**. THE REMAINING SIX SUMMARIES CARRY ONLY MEASURED OR EXPLICITLY-UNAVAILABLE NUMBERS.

**THE SCOPE OF THE SET IS ALSO STATED, BECAUSE THE COMPACTION REPLACES THE WHOLE 11.6 MB BODY.** THE SIX IDS ARE THE **PHASE-5** SLICES THE TRACKER CARRIES; THE LANE's RESUME POINTER (`P5-S30-repin`, THE ONE `[WIP]` SLICE, `plans/neatracing-voxel-racer.plans.md:578` AND `:829`) IS AMONG THEM. THE NARRATIVE OF THE OTHER ~270 SLICE IDS LEAVES THE LOG BODY, AND **IT REMAINS IN THE FILE's OWN GIT HISTORY** (HEAD `7f22d220 step-06`) — THAT IS WHAT "NO RAW ARCHIVE" MEANS HERE: NO SECOND COPY IS CREATED, AND THE PREVIOUS COMMIT IS THE ARCHIVE.

#### 3.7.2 Q2 — RESOLVED: THE THROWAWAY-INPUT ROUTE (D3) IS ACCEPTED

**THE ANSWER: NO TRACKED PRODUCER. `files_to_change` STAYS AT ITS THREE PATHS, THE TOOL STAYS A PURE RENDERER, AND NO PLAN RE-CUT IS NEEDED.** A TRACKED PRODUCER (`scripts/telemetry/log-compaction-summaries.mjs`) WOULD HAVE NEEDED A FOURTH PATH IN `files_to_change` (THE THREE-FILE DOCTRINE OF `plan-slice-quality.gate.mjs`), A NEW TRACKED FILE, AND A PLAN RE-CUT — FOR A LANE WHOSE TOOL IS ALREADY **UNTRACKED** (`git status --porcelain` SHOWS `?? scripts/telemetry/log-compaction.mjs` AND `?? scripts/telemetry/log-compaction.test.mjs`), SO A TRACKED PRODUCER WOULD SIT NEXT TO TWO UNTRACKED FILES AND CHANGE NOTHING ABOUT REPRODUCIBILITY.

**RE-DERIVABILITY IS SECURED BY THE `evidence` FIELD, NOT BY A GENERATOR.** EVERY SUMMARY IN §3.7.5 NAMES ITS OWN `path:line` ANCHOR IN THE RACER TRACKER AND THE OBSERVATION LEDGER IT WAS DERIVED FROM, SO A READER CAN RE-DERIVE EVERY NUMBER FROM A TRACKED PATH THAT IS NOT BEING DELETED BY THE COMPACTION.

**THE THROWAWAY INPUT's OWN CONTRACT IS FIXED HERE SO THE NEXT LANE CANNOT GET IT WRONG.** THE SUMMARIES JSON IS WRITTEN TO A **THROWAWAY PATH** (NOT INTO `files_to_change`, NOT COMMITTED), AND IT MUST BE **BOM-FREE** — A FILE WRITTEN BY WINDOWS POWERSHELL 5.1 `Set-Content -Encoding UTF8` CARRIES A BOM AND THE CLI's JSON READER REFUSES IT WITH **EXIT 2** (ALREADY RECORDED IN THE `## Latest validation evidence` OF THIS PLAN). THE COMPACTED LOG IS THE ONLY COMMITTED ARTIFACT.

#### 3.7.3 Q3 — RESOLVED: THE DANGLING POINTERS BELONG TO THE RACER TRACKER's OWN LANE

**THE ANSWER: THE OWNER IS THE PLAN OWNER OF `plans/neatracing-voxel-racer.plans.md`, AND THE WORK IS OWED BY A FOLLOW-UP SLICE IN THE RACER LANE — NOT BY `TR-S3-compact`, NOT BY THIS PLAN, AND NOT BY `TR-S3-green`.** THE RACER TRACKER IS IN **NO** `files_to_change` OF ANY SLICE IN THIS PLAN, SO THE RE-POINTERING CANNOT BE DONE HERE; AND IT MUST NOT BE DONE AS A SIDE EFFECT OF A COMPACTION, WHICH IS EXACTLY THE R9 LESSON THIS PLAN ALREADY LEARNED.

**THE PRECISE SCOPE: THE TEN VERIFIED LOG BATCHES** (164, 166, 167, 168, 169, 179, 183, 186, 188, 189) — **AND NO POINTER-OCCURRENCE TOTAL IS CARRIED** (SUPERSEDED 2026-12-03 BY RESOLVED DECISION #29, THE `B-F1-NUM` RESOLUTION): THE FIGURES "53", "39", "14" AND THE "50 / 9" FORM SPLIT REPRODUCE ONLY UNDER UNSTATED, MUTUALLY INCONSISTENT COUNTING RULES, SO THEY ARE DROPPED RATHER THAN CORRECTED (§3.7.0). ALL TEN BATCHES EXIST IN THE LOG TODAY AND ALL TEN LOSE THEIR TARGET WHEN THE BODY IS REWRITTEN.

**THE DISCLOSURE IS RECORDED IN TWO PLACES NOW AND OWED IN A THIRD, BECAUSE THE COMPACTED RACER LOG MAY ONLY CARRY THE SIX CARRIED IDS:**
1. **THIS ARTIFACT** (§3.7.3, the authoritative statement).
2. **`plans/completed/telemetry-repair.plans.md`** — `## Latest validation evidence` (THE MEASUREMENT) AND `## Resolved decisions` (THE DURABLE DECISION) OF THIS PASS.
3. **OWED TO `TR-S3-green` — ITS `slice_summary:` BLOCK IN `plans/completed/telemetry-repair.logs.md`** — **NOT YET WRITTEN: THAT FILE CARRIES 28 `slice_summary:` BLOCKS AND NONE OF THEM IS `TR-S3-green` YET.** IT IS THE TELEMETRY LANE's OWN LOG, WHICH ALREADY DECLARES THE `## Slice summaries` SECTION, SO IT IS THE ONE PLACE WHERE THE DISCLOSURE CAN LIVE WITHOUT POLLUTING THE RACER LOG's SIX-SUMMARY SET, AND IT IS WRITTEN BY THE `TR-S3-green` SLICE WHEN IT EXECUTES (OWED-WORK TABLE, §3.7.7).

**THE MITIGATION IS THE ACCOUNTING, NOT A SECOND COPY.** `## Compaction accounting` RECORDS `bytes_before`, `bytes_after`, `lines_before` AND `lines_after` (A FIXED POINT — THE TOOL SETTLES THE FIGURES AGAINST ITS OWN OUTPUT, `scripts/telemetry/log-compaction.mjs:186-193`, 8 ATTEMPTS), SO A READER SEES THE SCALE OF WHAT WAS REMOVED, AND THE REMOVED NARRATIVE REMAINS IN THE FILE's GIT HISTORY. **A FOLLOW-UP RACER-LANE SLICE OWNS THE RE-POINTERING: EVERY POINTER IN THE TEN-BATCH SCOPE MUST BE RE-POINTED AT A SUMMARY OR AT A NAMED COMMIT, NEVER LEFT AS A DEAD REFERENCE.**

#### 3.7.4 Q4 — RESOLVED: STEPS 31 AND 32 RIDE IN THE `decisions` OF THE `P5-S30-repin` SUMMARY

**THE ANSWER: YES — ACCEPT D4. NO PHASE-5 STEP-MAP RE-CUT, NO INVENTED SLICES.** STEPS 31 AND 32 ARE `[PLANNED]` STEP-ONLY ENTRIES (`plans/neatracing-voxel-racer.plans.md:328` AND `:329`) THAT OWN NO SLICE, AND THE PHASE-LEVEL `placeholder_steps` LIST MAKES THAT EXPLICIT.

**WHY A RE-CUT IS REFUSED, MEASURED RATHER THAN ASSUMED.**
- **A RE-CUT WOULD CHANGE THE VERY SET THE GATE READS.** `slices:` LISTS ARE THE GATE's `trackerSliceIds` (§3.7.0). RE-CUTTING THE RACER TRACKER's PHASE-5 STEP MAP TO GIVE STEPS 31 AND 32 A SLICE WOULD **ADD** IDS TO THAT SET — WHICH WOULD UNBLOCK `P5-S27A-green` AND `P5-S27A-overlay` **ONLY** BY CHANGING THE TRACKER, AND WOULD CHANGE THE RACER LANE's CONTRACT TO SERVE A TELEMETRY LANE's SUMMARISATION NEED. **THE TRACKER IS OUT OF THIS SLICE's WRITE SET IN ANY CASE.**
- **IT WOULD INVENT WORK THAT IS NOT AUTHORIZED.** A SLICE THAT IS INVENTED FOR A BOUNDARY THAT IS `[PLANNED]` AND UNOWNED IS A NEW DELIVERABLE, NOT A SUMMARY.
- **THE BOUNDARY IS ALREADY RECOVERABLE FROM A SUMMARY FIELD, WHICH IS EXACTLY WHAT AC-03C DEMANDS.** THE `decisions` FIELD IS A NON-EMPTY LIST OF THE DECISIONS THE SLICE TOOK, AND "THE NEXT TWO BOUNDARIES ARE CARRIED HERE AS DECISIONS AND NOT AS SLICES" IS A TRUE DECISION OF `P5-S30-repin`.

**THE CARRIER IS `P5-S30-repin` BECAUSE IT IS THE LANE's ACTIVE BOUNDARY** (`plans/neatracing-voxel-racer.plans.md:578` FOR THE `slices:` ROW, `:829` FOR THE `PlanUpdate:` STATUS RECORD), NOT BECAUSE IT OWNS STEPS 31 AND 32. ITS SUMMARY CARRIES ONE `decisions` ENTRY THAT NAMES BOTH STEPS AND ONE `evidence` ENTRY PER STEP, SO A READER OF THE COMPACTED LOG ALONE SEES THE NEXT TWO BOUNDARIES AND CAN OPEN THE TRACKER AT THE RIGHT LINE.

#### 3.7.5 THE COMPACTION DEFINITION — THE SIX SUMMARIES, FIELD BY FIELD

**THIS IS THE DEFINITION `TR-S3-green` IMPLEMENTS. IT IS NOT EXECUTED AGAINST THE TARGET LOG BY THIS PASS.** THE SUMMARIES BELOW WERE **EXECUTED** BY THE REAL TOOL IN A THROWAWAY SANDBOX AND READ BY THE REAL GATE (§3.7.1): **STATUS `compacted`, SIX SUMMARY BLOCKS, ZERO `unknown-summary-slice` FAILURES, THE ACCOUNTING A FIXED POINT.** THE SET BELOW IS THE ARTIFACT; THE IMPLEMENTER REBUILDS IT AS THE THROWAWAY JSON.

**THE FROZEN FIELD CONTRACT (`scripts/telemetry/log-compaction.mjs:124-145`): `outcome` ∈ {`pass`,`fail`,`partial`,`skipped`}; `decisions` = NON-EMPTY LIST OF NON-EMPTY STRINGS WITH NO LINE BREAK; `duration_ms`, `context_tokens`, `tool_executions` = A MEASURED NON-NEGATIVE WHOLE NUMBER (0 INCLUDED) OR `null`; `evidence` = A NON-EMPTY STRING OR A NON-EMPTY LIST OF NON-EMPTY STRINGS. A `null` COUNTER IS REFUSED UNLESS A `decisions` ENTRY **NAMES** IT (ALIASES `duration_ms|duration`, `context_tokens|context_token`, `tool_executions|tool_execution`) **AND** CARRIES A MARKER FROM {`unavailable`, `not_available`, `not_measurable`, `not_measured`, `not_reported`, `unknown`, `no_data`}. A DUPLICATE `slice_id` IS REFUSED.**

| # | `slice_id` | `outcome` | `tool_executions` | `duration_ms` | `context_tokens` | `evidence` |
|---|---|---|---|---|---|---|
| 1 | `P5-S30-repin` | `partial` | **813** | `null` | `null` | `:578`, `:829`, the observation ledger, the dispatch record |
| 2 | `P5-S30-red` | `pass` | `null` | `null` | `null` | `:530` |
| 3 | `P5-S30-damping` | `pass` | `null` | `null` | `null` | `:553` |
| 4 | `P5-S30-slip` | `skipped` | `null` | `null` | `null` | `:597` |
| 5 | `P5-S30-green` | `skipped` | `null` | `null` | `null` | `:616` |
| 6 | `P5-S30A-crossing-rebase` | `skipped` | `null` | `null` | `null` | `:729` |

(ALL `plans/neatracing-voxel-racer.plans.md` ANCHORS ABOVE ARE THAT FILE's OWN LINE NUMBERS.)

**THE MEASUREMENTS BEHIND EACH NUMBER — AND THE TWO THAT ARE JUDGEMENTS, NOT MEASUREMENTS.**
- **`P5-S30-repin` `tool_executions: 813` IS MEASURED**: 813 ROWS IN `logs/slice-ledger/tool-executions.jsonl` (789 `completed`, 24 `failed`, 19 DISTINCT `session_key`s, `seq` RANGE 3 485..7 021). **IT IS THE SLICE-ID-SCOPED LIFETIME COUNT, NOT A DISPATCH-WINDOW COUNT (R9), AND THE SCOPE IS STATED IN ITS OWN `decisions` ENTRY.**
- **`outcome: partial` IS A JUDGEMENT, AND THE JUDGEMENT IS STATED IN THE SUMMARY**: THE SLICE RAN (813 EXECUTIONS) AND ITS INDEPENDENT VERIFICATION VERDICT IS **STILL BLOCKED** (`green_light: NOT GRANTED` AT `plans/neatracing-voxel-racer.plans.md:829`), SO `partial` IS THE HONEST ENUM VALUE AND `pass` WOULD BE FALSE.
- **`outcome: pass` FOR `P5-S30-red` AND `P5-S30-damping` IS A JUDGEMENT** READ OFF THE TRACKER's OWN STATUS TOKENS (`:530` IS `[DONE 2026-11-22 - 03-red-testing (Tier 1) RED AUTHORED]`; `:553` IS `[DONE 2026-11-22 - 05-green-testing GREEN: OK: ...]`), AND THE REASON IS STATED IN EACH SUMMARY's OWN `decisions`.
- **`outcome: skipped` FOR THE THREE `[PLANNED]` IDS IS A JUDGEMENT** THAT SAYS THE TRUTH: THEY NEVER RAN, THEY TOOK NO DECISION OF THEIR OWN, AND THE SUMMARY SAYS SO **INSTEAD OF INVENTING A COUNT**.
- **`duration_ms: null` EVERYWHERE IS MEASURED-ABSENCE, NOT AN OMISSION**: THE DISPATCH RECORDS CARRY A `started_monotonic_ns` BASE AND **NO END STAMP**, AND THE BASES OF THE LANE ARE NOT ON ONE COMPARABLE CLOCK (E7).
- **`context_tokens: null` EVERYWHERE IS MEASURED-ABSENCE**: **EVERY** DISPATCH RECORD OF THE LANE CARRIES `context_tokens_delivered: null` (E5).
- **`tool_executions: null` FOR THE FIVE IDS WITH NO ROWS IS MEASURED-ABSENCE**: THE OBSERVATION LEDGER CARRIES **23 914** VALID ROWS OVER **41** DISTINCT IDS AND **ZERO** ROWS FOR `P5-S30-red`, `P5-S30-damping`, `P5-S30-slip`, `P5-S30-green` OR `P5-S30A-crossing-rebase`.
- **THE OBSERVATION LEDGER's OWN `outcome` VOCABULARY IS `completed|failed` — NOT THE CONTRACT's `pass|fail|partial|skipped`.** THE SUMMARY `outcome` IS THEREFORE A **MAPPING**, NEVER A COPY. THE LEDGER ROWS CARRY EXACTLY `seq`, `slice_id`, `session_key`, `bucket`, `outcome` — **NO TIMESTAMP, NO DURATION, NO TOKEN COUNT** — WHICH IS WHY TWO OF THE THREE COUNTERS CANNOT COME FROM THERE AT ALL.

**THE TWO FABRICATIONS THAT ARE RULED OUT (D2, KEPT):** **NEVER WRITE `0` FOR AN UNAVAILABLE COUNTER** (A MEASURED `0` IS ACCEPTED BY THE CONTRACT; A FABRICATED `0` IS A LIE), AND **NEVER COPY THE LIVE `4987` OF `TR-S3-compact` INTO A RACER SLICE** (IT IS A DIFFERENT SLICE's COUNT).

**THE RENDERED SHAPE IS THE GATE's SHAPE — VERIFIED, NOT ASSUMED.** THE TOOL EMITS `slice_summary:`-ROOTED FENCES (`scripts/telemetry/log-compaction.mjs:118`, `:453-455`), WHICH IS EXACTLY WHAT `extractSummaryBlocks` (`slice-ledger.gate.mjs:447-473`) PARSES, SO THE EMITTED `## Slice summaries` SECTION IS **ENFORCED** BY THE GATE (`summary_contract: "enforced"` IN THE MEASURED RUN) AND NOT INERT.

#### 3.7.6 THE STALE-POINTER HANDLING DEFINITION

**THE `TR-S1-red` TOKEN IS REMOVED BY THE BODY REWRITE, NOT BY A TARGETED EDIT. NO POINTER-SURVIVING EDIT IS AUTHORIZED, AND NO TARGETED EDIT IS NEEDED.**

- **WHERE THE TOKEN LIVES — MEASURED, EXACTLY TWO OCCURRENCES**: `plans/neatracing-voxel-racer.logs.md:46475` AND `:46485`. BOTH ARE INSIDE THE **K-8 STEP-30 PAUSE CLOSE-OUT** BLOCK, WHICH BEGINS AT `:46475` AND SITS UNDER THE `# ===== EVIDENCE BATCH 189` SECTION (`:46175`). `:46475` IS THE K-8 HEADING, WHICH NAMES THE TELEMETRY LANE's ACTIVE SLICE (`ACTIVE SLICE TR-S1-red`); `:46485` NAMES THE GATE INVOCATION (`slice-id: TR-S1-red`; `--plan= plans/telemetry-repair.plans.md`). **THEY ARE A CROSS-LANE POINTER INSIDE THE TELEMETRY LANE's OWN PAUSE RECORD — NOT PART OF THE RACER LANE's RESUME PATH.** THE RACER LANE's OPERATIVE-STATE RECORD IS A DIFFERENT LINE (`:43693`).
- **THEY DISAPPEAR BECAUSE THE WHOLE NARRATIVE BODY IS REPLACED** BY THE TITLE, THE `## Slice summaries` SECTION AND THE `## Compaction accounting` SECTION. THE COMPACTION IS A **FULL-BODY REWRITE**, NOT AN EDIT, SO THE TOKEN IS GONE AS A CONSEQUENCE OF THE REWRITE.
- **THE SUMMARIZER MUST NEVER RE-INTRODUCE THE TOKEN.** `FORBIDDEN_OUTPUT_TOKENS` (`scripts/telemetry/log-compaction.mjs:153-160`) INCLUDES `TR-S1-red` ALONGSIDE `sha256`, `sha1`, `md5`, `digest` AND THE REFUSED COUNTER SPELLING `tool_calls`, AND THE SCAN RUNS **ON THE RENDERED OUTPUT** (`findForbiddenToken`, CASE-INSENSITIVE), SO A SINGLE OCCURRENCE IN ANY `decisions` OR `evidence` FIELD REFUSES THE **WHOLE** COMPACTION WITH **ZERO BYTES WRITTEN**. **THE STALE POINTER MUST THEREFORE BE DESCRIBED, NEVER QUOTED** — THE SUMMARY SAYS THE POINTER TEXT IS REMOVED, AND NEVER NAMES IT.
- **THE SAME SCAN PLUS `HEX_DIGEST_PATTERN` (`\b[0-9a-f]{32,64}\b`) GUARDS THE OTHER TWO TRAPS.** THE TARGET LOG CARRIES **513** `sha256` MENTIONS, **38** `digest` MENTIONS AND **464** BARE HEX RUNS TODAY — ALL REMOVED BY THE REWRITE — AND THE SUMMARY SET MUST NOT CARRY ANY OF THEM: A 40-HEX COMMIT SHA IS A BARE HEX RUN AND IS REFUSED. **THE `evidence` POINTERS ARE `path:line` STRINGS AND DURABLE FILE PATHS, NEVER A COMMIT SHA.**
- **THE TRACKER-SIDE COPY IS A DIFFERENT SLICE's WORK AND IS NOT TOUCHED.** THE `TR-S1-red` POINTER IN `plans/neatracing-voxel-racer.plans.md` IS OWNED BY **`TR-S2-pointers`**, WHOSE `files_to_change` IS EXACTLY THAT ONE FILE (RESOLVED DECISION #6 OF THIS PLAN). **THE TRACKER COPY AND THE LOG COPY HAVE DIFFERENT OWNERS BY DESIGN, AND THIS PASS TOUCHED NEITHER.**
- **THE DISCLOSED DANGLING POINTERS ARE THE SECOND HALF OF THE STALE-POINTER HANDLING** (§3.7.3): THE TEN VERIFIED TRACKER→LOG BATCH POINTERS (164, 166, 167, 168, 169, 179, 183, 186, 188, 189), OWNED BY THE RACER LANE's PLAN OWNER, DISCLOSED IN TWO PLACES NOW AND OWED IN A THIRD.

#### 3.7.7 WHAT THIS PASS DID NOT DO, AND WHAT IT OWES THE NEXT LANE

**THIS PASS WROTE NO PRODUCTION BYTE, NO TEST BYTE AND NO LOG BYTE. IT RAN NO MUTATING GIT COMMAND. THE TARGET LOG IS UNTOUCHED AND THE COMPACTION WAS NOT RUN.**

| Owed to | The owed work |
|---|---|
| `TR-S3-compact` | The tool and its test are **UNTRACKED**; the slice is an **EDIT**, not a creation. The compaction itself is `TR-S3-green`'s deliverable. |
| `TR-S3-green` | Write the throwaway JSON **BOM-FREE**, run the tool against the real log, and record the accounting. Confirm the emitted section is `enforced` and that `unknown-summary-slice` is absent. |
| `TR-S3-green` | Record the **dangling tracker→log pointers (ten verified log batches)** (§3.7.3) in the telemetry lane's own `slice_summary:` block. |
| The racer lane's plan owner | Re-point every pointer in the ten-batch scope at a summary or a named commit. **Not this plan.** |
| The index-rebuild owner | The Cortex corpus still does not index `scripts/**/*.mjs` (R8). |

**ONE ITEM IS DISCLOSED AS AN OPEN QUESTION FOR THE PLAN OWNER, NOT DECIDED HERE:** THE SIX-SET BOUNDARY IS THE **PHASE-5** SLICE SET. THE COMPACTION REPLACES A BODY THAT CARRIES ~270 DISTINCT SLICE IDS ACROSS EVERY PHASE, AND THE PREVIOUS COMMITS ARE THE ONLY ARCHIVE OF THE REST. **IF THE PLAN OWNER WANTS THE COMPACTED LOG TO CARRY MORE THAN THE PHASE-5 SLICES, THE SET MUST BE WIDENED IN THE RACER TRACKER's OWN `slices:` LISTS FIRST — BECAUSE A SUMMARY THE TRACKER DOES NOT CARRY IS A GATE REFUSAL, MEASURED IN §3.7.1, NOT A MATTER OF TASTE.** THIS IS THE ONE PLACE WHERE THE ANSWER TO Q1 IS A **DOOR**, NOT A WALL.

---

## 4. LEDGER — the slice-ledger contract and the vacuity hole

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

## 5. BUDGET — model-consumption limits: NONE EXIST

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

## 6. VSCODE — the settings audit

See the `## VS Code settings audit` section of `plans/completed/telemetry-repair.plans.md` for the full five-table audit (local `.vscode/settings.json`, tracked `.vscode/mcp.json`, tracked root `.mcp.json`, local telemetry enablement, and the secrets audit). The additional measured facts behind that audit:

- `.gitignore:62` ignores `/.vscode/*` and `.gitignore:63` excepts ONLY `/.vscode/mcp.json`. Therefore `.vscode/settings.json` and `.vscode/tasks.json` are untracked, unreviewable and unreproducible. `.vscode/tasks.json` holds one task, `agents:routing-table:watch`.
- `.gitignore:56` ignores `logs/`; `.gitignore:52` ignores `.env`; `.gitignore:33` ignores `rag-index/data/*.sqlite`.
- `git check-ignore` confirms: `logs/telemetry/settings.json` IGNORED, `logs/telemetry/trace.jsonl` IGNORED, `.env` IGNORED, `.vscode/settings.json` IGNORED, `.vscode/mcp.json` VISIBLE, `.mcp.json` VISIBLE, `rag-index/data/turso-replica.sqlite` IGNORED, `data/mcp-session-override.json` VISIBLE.
- The root `.mcp.json` binds `neataptic-workflow-mcp` and `neataptic-validation-mcp` to `--plan=plans/mcp-active-binding.plans.md`. `Test-Path plans/mcp-active-binding.plans.md` returns FALSE. The only `plans/*.plans.md` files on disk are `cortex-plan-first-retrieval.plans.md` and `neatracing-voxel-racer.plans.md`.
- `data/mcp-session-override.json` is `{ "plan_path": "plans/neatracing-voxel-racer.plans.md" }` and takes precedence over the declared default inside `slice-advancement.gate.mjs:248-256`.
- `node scripts/telemetry/ensure-local-telemetry.mjs --check --json` returns `{"checked":true,"changed":[],"quarantined":[],"state":"OK","canonical":true,"settings_path":"C:\\NeatapticTS\\logs\\telemetry\\settings.json","settings":{"schema_version":1,"enabled":true,"signals":{"traces":true,"metrics":true,"logs":true},"exporter":{"type":"jsonl","path":"."}},"tracked_hook_registration":{"manifest":".github/hooks/cortex-refresh.json","observer":"scripts/agent-customization/hooks/slice-usage-hook.mjs","registered":true,"complete":true,"registered_under":["PostToolUse","PostToolUseFailure"],"missing":[]}}`.
- `scripts/telemetry/ensure-local-telemetry.mjs` owns the enablement lifecycle (`:18-19` the CREATE / UPGRADE / QUARANTINE contract, `:56` `DEFAULT_SETTINGS_DIR = path.join('logs', 'telemetry')`, `:58` `SETTINGS_FILE_NAME = 'settings.json'`, `:102` the option parser, `:150-165` the desired-settings builder, `:222-232` the canonicality comparison, `:269-286` `ensureSettings`, `:347-349` the settings-dir resolution, `:395` the exports). It never writes the tracked hook manifest `.github/hooks/cortex-refresh.json`.
- `src/observability/telemetry/telemetry.local-settings.ts:236-242` resolves the sink directory against the settings file's OWN directory, so `exporter.path: "."` means `logs/telemetry/`.
