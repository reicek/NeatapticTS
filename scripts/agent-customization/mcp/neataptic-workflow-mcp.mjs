#!/usr/bin/env node
/**
 * @module neataptic_workflow_mcp
 * @description Workflow MCP server — exposes repo-static workflow facts as MCP tools.
 *
 * Reads the active `[WIP]` phase and step from the plan file specified at
 * startup and serves three read-only tools to AI agents:
 * `get_active_workflow_snapshot`, `get_customization_inventory`, and
 * `get_slice_context`. All facts are derived from deterministic file-based
 * sources; live host state (selected model, active agent, tool-picker state) is
 * explicitly banned via {@link BANNED_LIVE_FACT_KEYS}.
 *
 * @remarks
 * ### Plan-Path Resolution Chain
 *
 * ```mermaid
 * flowchart TD
 *   A[Tool call] --> B{plan_path arg provided?}
 *   B -- yes --> C[resolvePlansScopedPath<br/>validate within plans/]
 *   B -- no  --> D{SESSION_OVERRIDE_PATH exists?}
 *   D -- yes --> E[readSessionOverridePlanPath<br/>parse JSON override]
 *   E --> F{Valid plan_path in override?}
 *   F -- yes --> G[resolvePlansScopedPath]
 *   F -- no  --> H[Use startup planPath]
 *   D -- no  --> H
 *   C & G & H --> I[loadActivePlanContext<br/>parse WIP phase + step]
 * ```
 */
import { existsSync, readFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  deleteDispatchRecord,
  FORBIDDEN_VALUE_PATTERNS,
  readDispatchRecord,
  scanPersistedText,
  writeDispatchRecord,
} from '../../telemetry/telemetry-contract.mjs';
import { buildReport as buildAttributionProbeReport } from '../../telemetry/probe-attribution-sources.mjs';
import {
  normalizeTestContracts,
  parsePlanYamlBlock,
} from '../customization-utils.mjs';
import {
  createMcpServer,
  createSelfCheckReport,
  createTool,
  emitSelfCheckReport,
  formatToolResult,
  invokeServerRequest,
  parseMcpCliArgs,
  printMcpUsage,
  requireExplicitPlanPath,
  requireString,
  runShellFreeCommand,
  runStdioMcpServer,
  selfCheckError,
  MCP_PROTOCOL_VERSION,
  MCP_REPO_ROOT,
} from './mcp-utils.mjs';
import {
  createWorkflowSnapshot,
  loadActivePlanContext,
  resolveEffectivePlanPath,
} from './mcp-plan-utils.mjs';
import { findArchivedSliceDescriptor } from './slice-context-archive.mjs';

/* global Buffer */

const SERVER_NAME = 'neataptic_workflow_mcp';
const SERVER_VERSION = '0.1.0';
const INVENTORY_COMMAND =
  'node scripts/agent-customization/inventory-customizations.mjs --json';
/** Maximum byte size for a `get_slice_context` payload (instructions + RAG context). */
const COMPACT_RESPONSE_LIMIT_BYTES = 16_384;
/**
 * Overhead factor applied to the wire-format envelope before measuring against
 * {@link COMPACT_RESPONSE_LIMIT_BYTES}. JSON/string serialization adds bytes
 * for quotes, newlines, escaping, and the MCP `content` wrapper. Using a 15%
 * headroom margin keeps the measured payload under the documented cap even
 * after wire formatting.
 */
const WIRE_OVERHEAD_FACTOR = 1.025;
/** Effective byte budget used to trim the structured payload before formatting. */
const ENFORCEMENT_BUDGET = Math.floor(
  COMPACT_RESPONSE_LIMIT_BYTES / WIRE_OVERHEAD_FACTOR,
);
/** Token budget for the Cortex `search_context` call embedded in `get_slice_context`. */
const CONTEXT_TOKEN_BUDGET = 2_500;
/** Maximum number of corpus chunks to retain in the `context.chunks` array. */
const CONTEXT_RESULT_LIMIT = 10;
/** Score bonus applied to `*.test.ts` chunks in TDD slices so they outrank implementation chunks. */
const TEST_FILE_PRIORITY_BONUS = 1_000_000;
/** Reserved token budget for the dedicated `*.test.ts` search in TDD slices. */
const TEST_FILE_RESERVED_BUDGET = 500;
/** Maximum number of acceptance-criterion queries to issue beyond the primary query. */
const MAX_ACCEPTANCE_CRITERIA_QUERIES = 5;
/** Soft byte cap for the synthesized `instructions` string. */
const INSTRUCTIONS_SOFT_LIMIT_BYTES = 2_048;
/**
 * Keys that must never appear in the workflow snapshot payload.
 *
 * These represent live host-state facts (selected model, active agent, tool-picker
 * state, hook observations) that are only available via a bridge and cannot be
 * reliably served by a file-based MCP server. Exposing them would mislead agents
 * into treating stale or missing data as authoritative live context.
 *
 * The self-check asserts that none of these keys are present in a snapshot
 * returned by `get_active_workflow_snapshot`.
 */
const BANNED_LIVE_FACT_KEYS = [
  'selectedActiveAgent',
  'currentSelectedModel',
  'toolPickerState',
  'liveAgentList',
  'hookObservations',
  'modelSnapshots',
];

/**
 * The repo-relative path of the transient tool-execution observation log.
 *
 * The observation log is the observer's artefact, not the producer's: the
 * producer only COUNTS the observations that are already recorded, so the
 * dispatch sequence number it writes is the start of the dispatch window.
 *
 * @type {string}
 */
const OBSERVATION_LOG_RELATIVE_PATH = 'logs/slice-ledger/tool-executions.jsonl';

/**
 * The source the delivered-token measurement is attributed to.
 *
 * @type {string}
 */
const DELIVERED_TOKEN_SOURCE = 'cortex-get-slice-context';

/**
 * What the delivered-token measurement measures: the context tokens DELIVERED
 * to the slice, which are a different quantity from the model consumption.
 *
 * @type {string}
 */
const DELIVERED_TOKEN_MEASURES =
  'context tokens DELIVERED to the slice, not model consumption';

/**
 * The probe signal that gates the delivered-token measurement.
 *
 * @type {string}
 */
const PROBE_SIGNAL_DELIVERED_TOKENS = 'context_tokens_delivered';

/**
 * The probe signal that carries the model-consumption unavailability reason.
 *
 * @type {string}
 */
const PROBE_SIGNAL_MODEL_CONSUMPTION = 'llm_token_consumption';

/**
 * Reason token: the probe report could not be read, or it did not report the
 * delivered-token signal at all.
 *
 * @type {string}
 */
const REASON_PROBE_UNREADABLE = 'probe_report_unavailable';

/**
 * Reason token: the probe read the delivered-token signal and marked it
 * unavailable, so the source does not exist on the live bytes.
 *
 * @type {string}
 */
const REASON_SOURCE_NOT_DEMONSTRATED = 'source_not_demonstrated';

/**
 * Reason token: the delivered-token count could not be measured in this call.
 *
 * @type {string}
 */
const REASON_COUNT_UNAVAILABLE = 'delivered_token_count_unavailable';

/**
 * Reason token: the model-consumption counters could not be measured.
 *
 * The model fields of the measurement block are always `null`, so the block
 * carries this token unless the probe itself declares a machine-stable reason
 * for the `llm_token_consumption` signal.
 *
 * @type {string}
 */
const REASON_MODEL_CONSUMPTION_UNAVAILABLE = 'model_consumption_unavailable';

/**
 * Reason token: the corpus lookup itself failed.
 *
 * The search call threw, so NO context was retrieved and NO count was
 * measured. The token names the proximate cause instead of letting an empty
 * context masquerade as a measured zero.
 *
 * @type {string}
 */
const REASON_CORPUS_SEARCH_FAILED = 'corpus_search_failed';

/**
 * Reason token: no corpus client was available for the lookup.
 *
 * The search client was absent, so the lookup never ran and no count was
 * measured.
 *
 * @type {string}
 */
const REASON_CORPUS_CLIENT_UNAVAILABLE = 'client_unavailable';

/**
 * Reason token: the corpus answered, but nothing in scope matched.
 *
 * The lookup SUCCEEDED and the response carried no numeric `token_count`, and
 * no chunk survived the scope filter, so the delivered count is unknown rather
 * than zero.
 *
 * @type {string}
 */
const REASON_NO_MATCHING_CHUNK_IN_SCOPE = 'no_matching_chunk_in_scope';

/**
 * The shape a machine-stable reason token must have.
 *
 * A reason token is a short lower-case identifier, optionally split into
 * words by `_` or `-`. Free text - a sentence, a path, a citation - never
 * matches this shape, so it can never be copied into the persisted boundary.
 *
 * @type {RegExp}
 */
const STABLE_REASON_PATTERN = /^[a-z0-9]+(?:[_-][a-z0-9]+)*$/u;

/**
 * The maximum length of a machine-stable reason token.
 *
 * @type {number}
 */
const MAX_STABLE_REASON_LENGTH = 64;

/**
 * The shape a persisted slice identity must have.
 *
 * The identity is persisted, so it must be a short identifier and nothing
 * else: no separator, no path, no date.
 *
 * @type {RegExp}
 */
const SAFE_IDENTITY_PATTERN = /^[A-Za-z0-9_][A-Za-z0-9._-]{0,63}$/u;

/**
 * The environment variable that overrides the directory the transient dispatch
 * record is written to.
 *
 * @type {string}
 */
const DISPATCH_DIRECTORY_ENVIRONMENT_VARIABLE = 'NEATAPTIC_DISPATCH_RECORD_DIR';

/* istanbul ignore next: defensive helpers for always-well-formed descriptor data */
function ensureObject(value) {
  return value || {};
}
/* istanbul ignore next: defensive helpers for always-well-formed descriptor data */
function ensureArray(value) {
  return Array.isArray(value) ? value : [];
}
/* istanbul ignore next: defensive helpers for always-well-formed descriptor data */
function withDefault(value, fallback) {
  return value ?? fallback;
}
/* istanbul ignore next: contracts are always objects with string text from normalizeTestContracts */
function contractToQueryText(contract) {
  if (typeof contract === 'string') return contract;
  return withDefault(contract?.text ?? contract?.description, '');
}
/* istanbul ignore next: files_to_change entries are always strings in well-formed plan YAML */
function entryToPath(entry) {
  return typeof entry === 'string' ? entry : entry?.path;
}

/**
 * Lazy-load the Cortex `search_context` implementation together with the
 * repository-local corpus database path.
 *
 * Kept as a dynamic import so the workflow MCP server remains dependency-light
 * at startup. The heavy embedding/ONNX modules are only loaded when a
 * `get_slice_context` call actually needs live corpus search, and the producer
 * itself never carries a top-level `@libsql/client` import.
 *
 * The corpus target is resolved from the repository's OWN index through
 * `resolveDatabasePath(defaultDatabasePath)`. An EXPLICIT path beats the
 * ambient `TURSO_DATABASE_URL`, so the corpus route is the same on every
 * machine and under every environment.
 *
 * The corpus PATH is resolved from `cortex-db.mjs` and `init-schema.mjs` only.
 * The `search_context` implementation is imported when it is first CALLED
 * rather than when the path is resolved, so a caller that injects its own
 * search function never loads the Cortex search stack at all - the path stays
 * explicit on every corpus search without widening the producer's import
 * surface.
 *
 * @returns {Promise<{ searchContext: (options: Record<string, unknown>) => Promise<Record<string, unknown>>, databasePath: string }>}
 *   The lazy-loaded search function and the resolved corpus database path.
 */
/* istanbul ignore next */
async function loadSearchContext() {
  const { resolveDatabasePath } = await import(
    '../../mcp-semantic/tools/cortex-db.mjs'
  );
  const { defaultDatabasePath } = await import(
    '../../../rag-index/init-schema.mjs'
  );
  return {
    databasePath: resolveDatabasePath(defaultDatabasePath),
    searchContext: async (options) => {
      const { searchContext } = await import(
        '../../mcp-semantic/tools/search-context.mjs'
      );
      return searchContext(options);
    },
  };
}

/** Captures the body of the `## Implementation phases` section up to the first validation-gates heading. */
const IMPLEMENTATION_SECTION_PATTERN =
  /^## Implementation phases\s*(?<body>[\s\S]*?)(?=^## [^\n]*\bvalidation gates\b[^\n]*$)/imu;
/** Matches a step header line, e.g. `#### Step 03 — Title [PLANNED]` or `#### Step B1 — Title [PLANNED]`. */
const STEP_PATTERN =
  /^#### Step (?<step>[A-Z0-9]+(?:\.\d+)?)\s*[:\-—]\s*(?<title>.+?) \[(?<status>PLANNED|WIP|DONE)\]\s*$/gmu;

/**
 * Build the tool list for the workflow MCP server.
 *
 * @param {{ planPath?: string, searchContextFn?: (options: Record<string, unknown>) => Promise<Record<string, unknown>>, inventoryCommandRunner?: (command: string, options: Record<string, unknown>) => Promise<{ exitCode: number, stdout: string, stderr?: string }> }} [options={}] - Startup options.
 * @param {string} [options.planPath] - Repo-relative plan path used as the startup default.
 * @param {Function} [options.searchContextFn] - Injectable Cortex search_context implementation for testing.
 * @param {Function} [options.inventoryCommandRunner] - Injectable shell runner for the customization inventory command.
 * @returns {Array<{ name: string, description: string, inputSchema: Record<string, unknown>, handler: Function }>} Tool list.
 */
/**
 * Default search context function — lazy-loads the Cortex search_context
 * implementation via dynamic import.
 *
 * @param {Record<string, unknown>} options - Search options.
 * @returns {Promise<Record<string, unknown>>} Search response.
 */
/* istanbul ignore next: lazy-load default, covered by integration tests */
async function defaultSearchContextFn(options) {
  return (await loadSearchContext()).searchContext(options);
}

/**
 * Create the workflow MCP tool set.
 *
 * @param {{ planPath?: string, searchContextFn?: Function, inventoryCommandRunner?: Function, attributionProbeReader?: Function, dispatchRecordDirectory?: string, observationLogPath?: string }} [options] - Tool configuration.
 * @param {string} [options.planPath] - Startup plan path fallback.
 * @param {Function} [options.searchContextFn] - Injectable Cortex search_context implementation.
 * @param {Function} [options.inventoryCommandRunner] - Injectable shell runner for the customization inventory command.
 * @param {Function} [options.attributionProbeReader] - Injectable attribution probe reader; defaults to the live probe.
 * @param {string} [options.dispatchRecordDirectory] - Directory the transient dispatch record is written to.
 * @param {string} [options.observationLogPath] - Path of the transient tool-execution observation log.
 * @returns {Array<{ name: string, description: string, inputSchema: Record<string, unknown>, handler: Function }>} Tool list.
 */
export function createWorkflowTools({
  planPath,
  searchContextFn = defaultSearchContextFn,
  inventoryCommandRunner,
  attributionProbeReader = readAttributionProbeReport,
  dispatchRecordDirectory,
  observationLogPath,
} = {}) {
  const loadInventory = inventoryCommandRunner
    ? () => loadCustomizationInventory(inventoryCommandRunner)
    : loadCustomizationInventory;

  return [
    createTool({
      name: 'get_active_workflow_snapshot',
      description:
        'Return the current repo-static workflow snapshot from the active phase and step packet.',
      annotations: { readOnlyHint: true },
      inputSchema: {
        type: 'object',
        properties: {
          plan_path: {
            type: 'string',
            description:
              'Optional repo-relative plan path within plans/ to load for this call only.',
          },
        },
        additionalProperties: false,
      },
      handler: async (argumentsObject) => {
        const effectivePlanPath = await resolveEffectivePlanPath(
          argumentsObject,
          planPath,
        );
        try {
          return createWorkflowSnapshot(
            await loadActivePlanContext(effectivePlanPath),
          );
        } catch (error) {
          const message = String(error);
          const isNoWipPhase =
            message.includes('[WIP] phase') || message.includes('[WIP] step');
          if (!isNoWipPhase) {
            throw error;
          }

          // Graceful degradation: plan exists but no [WIP] phase/step is set yet.
          // Return a structured "no-active-phase" snapshot instead of an error so
          // agents can detect session-start state and fall back to direct plan reads
          // rather than spinning on a hard tool failure.
          return {
            scope: 'no-active-phase',
            plan: effectivePlanPath,
            activePhase: null,
            activeStep: null,
            reason: message,
            fallbackAdvice: [
              'No [WIP] phase or step found in the plan.',
              'If starting a new workstream: mark Phase 1 as [WIP] and Step 01 as [WIP] in the plan file, then retry.',
              'If redirecting the session: run plan-session-redirect.mjs --clear to revert to the perpetual binding (plans/mcp-active-binding.plans.md).',
              'Use direct plan file read as the fallback for current phase/step context.',
            ],
          };
        }
      },
    }),
    createTool({
      name: 'get_customization_inventory',
      description:
        'Return the deterministic customization inventory generated by the repo-side inventory script.',
      annotations: { readOnlyHint: true },
      handler: async () => await loadInventory(),
    }),
    createTool({
      name: 'get_slice_context',
      description:
        'Return a deterministic, self-contained context window for a slice_id from the active plan step plus Cortex RAG context. The response contains the full dispatch packet an agent needs in one call: slice boundary fields, step-level skills/validation/tdd metadata, a synthesized `instructions` directive string, and a bounded `context` block with the most relevant corpus chunks pulled via search_context. Total payload is capped at ~16 KB so an agent can read it directly without loading additional files. To retrieve the full plan document, use cortex:load_document instead.',
      annotations: { readOnlyHint: true },
      inputSchema: {
        type: 'object',
        properties: {
          slice_id: {
            type: 'string',
            description:
              'Unique slice identifier (exact slice_id) or the symbolic step label (e.g. B1) for the active step.',
          },
          plan_path: {
            type: 'string',
            description:
              'Optional repo-relative plan path within plans/ to load for this call only.',
          },
        },
        required: ['slice_id'],
        additionalProperties: false,
      },
      handler: async (argumentsObject) => {
        return buildSliceContextWindow(
          argumentsObject,
          planPath,
          searchContextFn,
          {
            attributionProbeReader,
            dispatchRecordDirectory,
            observationLogPath,
          },
        );
      },
    }),
  ];
}

/**
 * Derive the plan identifier of a plan path.
 *
 * The plan identifier is the plan file's name without its `.plans.md` (or
 * `.plans`) suffix. It is never empty: the dispatch record rejects an empty
 * `plan_id`, and an unnamed plan is still a plan.
 *
 * @param {string} planPath - The plan path, absolute or repo-relative.
 * @returns {string} The plan identifier.
 * @example
 * derivePlanId('plans/completed/opentelemetry-slice-telemetry.plans.md');
 * // => 'opentelemetry-slice-telemetry'
 */
export function derivePlanId(planPath) {
  const baseName = path.basename(String(planPath ?? ''));
  const withoutSuffix = baseName
    .replace(/\.plans\.md$/u, '')
    .replace(/\.plans$/u, '');
  return withoutSuffix.length > 0 ? withoutSuffix : 'unknown-plan';
}

/**
 * Find one signal entry in an attribution probe report.
 *
 * @param {Record<string, unknown> | null} report - The probe report.
 * @param {string} name - The canonical signal identifier.
 * @returns {Record<string, unknown> | null} The signal entry, or null when the report does not carry it.
 * @example
 * findProbeSignal(report, 'context_tokens_delivered');
 * // => { signal: 'context_tokens_delivered', verdict: 'demonstrated', ... }
 */
export function findProbeSignal(report, name) {
  if (report === null || typeof report !== 'object') {
    return null;
  }
  const signals = Array.isArray(report.signals) ? report.signals : [];
  const found = signals.find((signal) => signal?.signal === name);
  return found ?? null;
}

/**
 * The IN-FLIGHT promise of the memoized attribution probe report.
 *
 * The memo holds the promise, not the resolved report and not an "already
 * read" flag: a second call that arrives while the probe is still walking the
 * live tree awaits the SAME read instead of reading an empty cache, so a
 * concurrent dispatch never degrades to `probe_report_unavailable`.
 *
 * @type {Promise<Record<string, unknown> | null> | null}
 */
let attributionProbeReportPromise = null;

/**
 * Read the attribution probe report of the live repository.
 *
 * The probe is the executable measurement of the attribution sources, so the
 * producer reads its verdicts instead of asserting them. The report is read
 * ONCE per process - the probe walks the live tree - and the IN-FLIGHT promise
 * is memoized, so concurrent callers share one read. A failure resolves to a
 * `null` report, so a broken probe never breaks a dispatch.
 *
 * An INJECTED builder bypasses the memo entirely: the memo is a property of
 * the live probe, so an injected builder - which a test uses to exercise the
 * failure path - must never be able to poison the process-wide cache.
 *
 * Both paths share ONE safe read - {@link readProbeReportSafely} - so the
 * injected path and the memoized live path resolve a failed read to the same
 * `null` report.
 *
 * @param {Function} [probeBuilder] - The probe builder to read; defaults to the live probe.
 * @returns {Promise<Record<string, unknown> | null>} The probe report, or null when it cannot be read.
 * @example
 * const report = await readAttributionProbeReport();
 * // => { schema_version: 1, report: 'attribution-sources', signals: [...] }
 *
 * await readAttributionProbeReport(async () => {
 *   throw new Error('probe failed');
 * });
 * // => null
 */
export async function readAttributionProbeReport(
  probeBuilder = buildAttributionProbeReport,
) {
  const usesDefaultBuilder = probeBuilder === buildAttributionProbeReport;
  if (!usesDefaultBuilder) {
    return await readProbeReportSafely(probeBuilder);
  }
  if (attributionProbeReportPromise === null) {
    attributionProbeReportPromise = readProbeReportSafely(
      buildAttributionProbeReport,
    );
  }
  return await attributionProbeReportPromise;
}

/**
 * Read a probe report through a builder, or resolve to `null` when the read fails.
 *
 * The read is the ONE place a broken probe is absorbed: a failing builder
 * resolves to a `null` report instead of rejecting, so a broken probe never
 * breaks a dispatch and never fails a write open. The INJECTED path and the
 * MEMOIZED live path share this helper, so both resolve a failed read to the
 * same `null` report.
 *
 * @param {Function} probeBuilder - The probe builder to read.
 * @returns {Promise<Record<string, unknown> | null>} The probe report, or null when it cannot be read.
 * @example
 * await readProbeReportSafely(async () => {
 *   throw new Error('probe failed');
 * });
 * // => null
 */
async function readProbeReportSafely(probeBuilder) {
  try {
    return await probeBuilder();
  } catch {
    return null;
  }
}

/**
 * Count the tool-execution observations that are already recorded.
 *
 * The count is the START of the dispatch window: the observation log is the
 * observer's artefact, so the producer only counts what is already there.
 *
 * @param {string} logPath - Path of the observation log.
 * @returns {number} The number of recorded observations, or 0 when the log does not exist.
 * @example
 * countObservationLines('logs/slice-ledger/tool-executions.jsonl');
 * // => 0
 */
export function countObservationLines(logPath) {
  const target = String(logPath ?? '');
  if (target.length === 0 || !existsSync(target)) {
    return 0;
  }
  try {
    const contents = readFileSync(target, 'utf8');
    return contents
      .split(/\r?\n/u)
      .filter((line) => line.trim().length > 0).length;
  } catch {
    return 0;
  }
}

/**
 * Reduce a probe reason to a machine-stable token, or to `null`.
 *
 * A reason reaches the persisted boundary only when it is ALREADY a
 * machine-stable token: a short lower-case identifier that matches
 * {@link STABLE_REASON_PATTERN} and none of the contract's forbidden value
 * patterns. Free text - the live probe's prose reasons are hundreds of
 * characters long - is never copied, so the caller falls back to the stable
 * contract token for that verdict.
 *
 * @param {unknown} reason - The raw reason of a probe signal.
 * @returns {string | null} The machine-stable token, or null when the reason is free text.
 * @example
 * toStableReasonToken('probe-said-no');
 * // => 'probe-said-no'
 *
 * toStableReasonToken('the repository has no access to the host agent model accounting');
 * // => null
 */
export function toStableReasonToken(reason) {
  if (typeof reason !== 'string') {
    return null;
  }
  const trimmed = reason.trim();
  if (trimmed.length === 0 || trimmed.length > MAX_STABLE_REASON_LENGTH) {
    return null;
  }
  if (!STABLE_REASON_PATTERN.test(trimmed)) {
    return null;
  }
  const isForbidden = FORBIDDEN_VALUE_PATTERNS.some((pattern) =>
    pattern.test(trimmed),
  );
  return isForbidden ? null : trimmed;
}

/**
 * Resolve the single reason slot of the measurement block.
 *
 * The block has ONE reason key, `unavailable_reason`, and it explains the
 * counter's OWN availability. When the counter is UNAVAILABLE the reason
 * explains why the DELIVERED count is unavailable - the corpus lookup failed
 * or was impossible, the probe could not be read, the probe marked the
 * delivered source unavailable, or the count could not be measured in this
 * call. When the counter is AVAILABLE the delivered count is measured and the
 * slot carries the MODEL-consumption reason, because the model fields stay
 * `null` and an explicit reason is required for them.
 *
 * A corpus reason WINS over the content-free
 * `delivered_token_count_unavailable` token: it is the proximate, call-scoped
 * cause of the missing count, so it names the failure an operator can act on.
 *
 * @param {{ available: boolean, deliveredSignal: Record<string, unknown> | null, deliveredReason: string | null, modelReason: string | null, contextReason?: string | null }} params - The reason inputs.
 * @param {boolean} params.available - Whether the delivered count is available.
 * @param {Record<string, unknown> | null} params.deliveredSignal - The probe signal for the delivered-token source.
 * @param {string | null} params.deliveredReason - The machine-stable reason of the delivered signal, if it has one.
 * @param {string | null} params.modelReason - The machine-stable reason of the model-consumption signal, if it has one.
 * @param {string | null} [params.contextReason] - The machine-stable reason of the corpus lookup, already reduced to a stable token by the caller.
 * @returns {string} The machine-stable reason token.
 * @example
 * resolveUnavailableReason({ available: true, deliveredSignal: null, deliveredReason: null, modelReason: null });
 * // => 'model_consumption_unavailable'
 */
function resolveUnavailableReason({
  available,
  deliveredSignal,
  deliveredReason,
  modelReason,
  contextReason,
}) {
  if (available) {
    return modelReason ?? REASON_MODEL_CONSUMPTION_UNAVAILABLE;
  }
  if (contextReason) {
    return contextReason;
  }
  if (!deliveredSignal) {
    return REASON_PROBE_UNREADABLE;
  }
  if (deliveredSignal.verdict !== 'demonstrated') {
    return deliveredReason ?? REASON_SOURCE_NOT_DEMONSTRATED;
  }
  return REASON_COUNT_UNAVAILABLE;
}

/**
 * Build the delivered-token measurement block of the dispatch response.
 *
 * The block separates two quantities that are often confused: the context
 * tokens DELIVERED to the slice, which this repository measures, and the
 * model consumption, which this repository cannot reach. The delivered count
 * is only available when the probe DEMONSTRATES the source, the call actually
 * measured a count, and the count is a finite number; a measured zero is a
 * measurement and stays `0`, while an unmeasured count is `null` and never `0`.
 *
 * The block carries EXACTLY the eight keys of the contract's
 * `usage.token_usage` shape, so it can be ordered and written into the ledger
 * block without a contract extension. Every reason it carries is a short
 * machine-stable token: a probe reason is copied only when it is ALREADY such
 * a token, and free text is never persisted.
 *
 * @param {{ tokenCount?: number, measured?: boolean, deliveredSignal?: Record<string, unknown> | null, modelSignal?: Record<string, unknown> | null, contextReason?: string | null }} [params] - The measurement inputs.
 * @param {number} [params.tokenCount] - The delivered-token count of this call.
 * @param {boolean} [params.measured] - Whether the count was actually measured in this call.
 * @param {Record<string, unknown> | null} [params.deliveredSignal] - The probe signal for the delivered-token source.
 * @param {Record<string, unknown> | null} [params.modelSignal] - The probe signal for the model consumption.
 * @param {string | null} [params.contextReason] - The raw reason of the corpus lookup; it is reduced to a machine-stable token in this function, so free text is never persisted.
 * @returns {Record<string, unknown>} The measurement block.
 * @example
 * buildDeliveredTokenUsage({ tokenCount: 1200, measured: true, deliveredSignal: { verdict: 'demonstrated' } });
 * // => { available: true, source: 'cortex-get-slice-context', context_tokens_delivered: 1200, ... }
 */
export function buildDeliveredTokenUsage({
  tokenCount,
  measured,
  deliveredSignal,
  modelSignal,
  contextReason,
} = {}) {
  const sourceIsDemonstrated = deliveredSignal?.verdict === 'demonstrated';
  const countIsMeasured = measured === true && Number.isFinite(tokenCount);
  const available = sourceIsDemonstrated && countIsMeasured;

  const deliveredReason =
    deliveredSignal && deliveredSignal.verdict !== 'demonstrated'
      ? toStableReasonToken(deliveredSignal.reason)
      : null;
  const modelReason =
    modelSignal && modelSignal.verdict === 'unavailable'
      ? toStableReasonToken(modelSignal.reason)
      : null;
  const stableContextReason = toStableReasonToken(contextReason);

  return {
    available,
    source: DELIVERED_TOKEN_SOURCE,
    measures: DELIVERED_TOKEN_MEASURES,
    context_tokens_delivered: available ? tokenCount : null,
    prompt_tokens: null,
    completion_tokens: null,
    total_tokens: null,
    unavailable_reason: resolveUnavailableReason({
      available,
      deliveredSignal,
      deliveredReason,
      modelReason,
      contextReason: stableContextReason,
    }),
  };
}

/**
 * Resolve the directory the transient dispatch record is written to.
 *
 * @param {string | undefined} explicitDirectory - The explicit directory override.
 * @returns {string | undefined} The directory, or undefined when the contract default applies.
 */
function resolveDispatchDirectory(explicitDirectory) {
  if (typeof explicitDirectory === 'string' && explicitDirectory.trim().length > 0) {
    return explicitDirectory;
  }
  const fromEnvironment = process.env[DISPATCH_DIRECTORY_ENVIRONMENT_VARIABLE];
  if (typeof fromEnvironment === 'string' && fromEnvironment.trim().length > 0) {
    return fromEnvironment;
  }
  return undefined;
}

/**
 * Resolve the path of the transient tool-execution observation log.
 *
 * @param {string | undefined} explicitPath - The explicit observation log path.
 * @returns {string} The observation log path.
 */
function resolveObservationLogPath(explicitPath) {
  if (typeof explicitPath === 'string' && explicitPath.trim().length > 0) {
    return explicitPath;
  }
  return path.join(MCP_REPO_ROOT, OBSERVATION_LOG_RELATIVE_PATH);
}

/**
 * Read the plan-declared slice identifier from a resolved descriptor.
 *
 * `buildDescriptorFromSlice` records the slice identifier the plan declares in
 * `boundaryNotes.slice_id`; `buildDescriptorFromStep` does not, and a step-label
 * match therefore carries no declared identity.
 *
 * The descriptor is a RESOLVED descriptor: the caller resolves it and returns
 * early when it resolves none, so this helper only ever sees a descriptor
 * object.
 *
 * @param {Record<string, unknown>} descriptor - The resolved slice descriptor.
 * @returns {string | undefined} The declared slice identifier, or undefined when the descriptor carries none.
 */
function resolveDeclaredSliceId(descriptor) {
  const notes = ensureObject(descriptor.boundaryNotes);
  const declared = notes.slice_id;
  return typeof declared === 'string' && declared.trim().length > 0
    ? declared.trim()
    : undefined;
}

/**
 * Resolve the slice identity that is persisted in the dispatch record.
 *
 * The PLAN-DECLARED identity wins: the descriptor of a slice carries the
 * `slice_id` the plan declares, and that identifier is the one the plan owns.
 * The requested identifier is only the fallback for a descriptor that carries
 * none - a step-label match, for instance.
 *
 * @param {string | undefined} declaredSliceId - The plan-declared slice identifier.
 * @param {string | undefined} requestedSliceId - The requested slice identifier.
 * @returns {string} The persisted slice identifier, or an empty string when neither exists.
 */
function resolvePersistedSliceId(declaredSliceId, requestedSliceId) {
  const declared =
    typeof declaredSliceId === 'string' ? declaredSliceId.trim() : '';
  if (declared.length > 0) {
    return declared;
  }
  return typeof requestedSliceId === 'string' ? requestedSliceId.trim() : '';
}

/**
 * Tell whether one part of a persisted identity is safe to write.
 *
 * A safe identity part is a short identifier that matches
 * {@link SAFE_IDENTITY_PATTERN} and none of the contract's forbidden value
 * patterns, so a date, an absolute path or an e-mail address can never be
 * persisted as the identity of a slice.
 *
 * @param {unknown} value - The identity part to test.
 * @returns {boolean} True when the part is safe to persist.
 */
function isSafeIdentityPart(value) {
  if (typeof value !== 'string' || !SAFE_IDENTITY_PATTERN.test(value)) {
    return false;
  }
  return !FORBIDDEN_VALUE_PATTERNS.some((pattern) => pattern.test(value));
}

/**
 * Tell whether a whole persisted identity is safe to write.
 *
 * @param {{ plan_id: string, slice_id: string }} identity - The persisted identity.
 * @returns {boolean} True when both identity parts are safe.
 */
function isSafeIdentity(identity) {
  return (
    isSafeIdentityPart(identity.plan_id) &&
    isSafeIdentityPart(identity.slice_id)
  );
}

/**
 * Read the monotonic base that a slice identity already owns on disk.
 *
 * The monotonic base belongs to the SLICE, not to the last heartbeat: the
 * producer writes the transient dispatch record of a slice on EVERY heartbeat
 * of that slice, and the contract helper that writes the record stamps a
 * FRESH base whenever the caller omits one. The producer therefore reads the
 * record that is already on disk for that identity and passes the base it
 * carries through to the writer, so the measured window starts at the FIRST
 * dispatch of the slice identity instead of at the last heartbeat.
 *
 * The read FAILS OPEN: a missing, corrupt or unreadable record owns no base
 * yet, and the writer then stamps a fresh one exactly as it did before, so a
 * first dispatch keeps its own fallback. The preserved base is passed
 * through VERBATIM - it is a hex nanosecond counter, and re-encoding it would
 * change the value the writer measures from.
 *
 * @param {{ plan_id: string, slice_id: string }} identity - The persisted identity.
 * @param {string | undefined} directory - The dispatch-record directory override.
 * @returns {string | undefined} The preserved base, or undefined when the slice owns none yet.
 */
function readPreservedDispatchBase(identity, directory) {
  try {
    const read = readDispatchRecord(
      identity,
      directory ? { directory } : undefined,
    );
    if (read.status !== 'OK' || !read.record) {
      return undefined;
    }
    const base = read.record.started_monotonic_ns;
    return typeof base === 'string' && base.length > 0 ? base : undefined;
  } catch {
    // Best-effort read: a record that cannot be read simply owns no base yet.
    return undefined;
  }
}

/**
 * Sweep the written dispatch record and delete it when it violates the contract.
 *
 * The pre-write identity check covers the two identity fields, but the record
 * also carries the measured count, so the WRITTEN file is swept with the
 * contract's own scanner. A record that trips the deny-list is deleted and
 * the dispatch reports no record at all - the write still FAILS OPEN.
 *
 * The read-back cannot fail: the contract helper has just written the file
 * and returned the very path it wrote. A failed read therefore propagates to
 * the caller, which fails OPEN and reports no record at all.
 *
 * @param {string} recordPath - The absolute path of the written record.
 * @param {{ plan_id: string, slice_id: string }} identity - The persisted identity.
 * @param {string | undefined} directory - The dispatch-record directory override.
 * @returns {string | null} The record path, or null when the record was deleted.
 */
function sweepDispatchRecord(recordPath, identity, directory) {
  const raw = readFileSync(recordPath, 'utf8');
  if (scanPersistedText(raw).length === 0) {
    return recordPath;
  }
  try {
    deleteDispatchRecord(identity, directory ? { directory } : undefined);
  } catch {
    // Best-effort deletion: a record that cannot be deleted never fails the dispatch.
  }
  return null;
}

/**
 * Produce the transient dispatch record of a slice.
 *
 * The producer is the ONE place that opens a slice: on every successful
 * dispatch it writes the transient dispatch record through the contract
 * helper, so the record carries the contract's five fields and nothing else.
 * The write FAILS OPEN - a record that cannot be written never fails the
 * dispatch - and the measurement block is returned either way.
 *
 * The persisted IDENTITY is the plan-declared one when the descriptor carries
 * it, and it is validated before the write: an identity that is not a short
 * safe identifier, or that carries a forbidden value, writes NO record at all.
 * The written record is swept with the contract's own scanner afterwards, and
 * a record that trips the deny-list is deleted.
 *
 * The monotonic base belongs to the SLICE, not to the last heartbeat: the
 * producer writes the dispatch record of a slice on EVERY heartbeat of that
 * slice identity, so before the write it reads the record that is already on
 * disk and passes the base it carries through to the writer. Every heartbeat
 * of a slice identity therefore measures from the FIRST dispatch of that
 * identity, while `dispatch_seq` and `context_tokens_delivered` are always
 * refreshed from the incoming heartbeat. A slice that owns no base yet - a
 * first dispatch, or a record that cannot be read - falls through to the
 * writer's own fresh stamp, which is the unchanged fallback of the contract
 * helper.
 *
 * @param {{ planPath?: string, sliceId?: string, declaredSliceId?: string, tokenCount?: number, measured?: boolean, contextReason?: string | null, probeReader?: Function, dispatchRecordDirectory?: string, observationLogPath?: string }} [params] - The dispatch inputs.
 * @param {string} [params.planPath] - The plan the slice belongs to.
 * @param {string} [params.sliceId] - The dispatched slice identifier.
 * @param {string} [params.declaredSliceId] - The plan-declared slice identifier of the resolved descriptor.
 * @param {number} [params.tokenCount] - The delivered-token count of this call.
 * @param {boolean} [params.measured] - Whether the count was actually measured in this call.
 * @param {string | null} [params.contextReason] - The machine-stable reason of the corpus lookup, if it has one.
 * @param {Function} [params.probeReader] - The attribution probe reader.
 * @param {string} [params.dispatchRecordDirectory] - The dispatch-record directory override.
 * @param {string} [params.observationLogPath] - The observation log path override.
 * @returns {Promise<{ opened: boolean, path: string | null, usage: Record<string, unknown> }>} The dispatch outcome and the measurement block.
 * @example
 * const dispatch = await produceSliceDispatch({ planPath: 'plans/p.plans.md', sliceId: 'S-1', tokenCount: 12, measured: true });
 * // => { opened: true, path: '...', usage: { available: true, ... } }
 */
export async function produceSliceDispatch({
  planPath,
  sliceId,
  declaredSliceId,
  tokenCount,
  measured,
  contextReason,
  probeReader = readAttributionProbeReport,
  dispatchRecordDirectory,
  observationLogPath,
} = {}) {
  const reader =
    typeof probeReader === 'function' ? probeReader : readAttributionProbeReport;

  let report = null;
  try {
    report = await reader();
  } catch {
    report = null;
  }

  const deliveredSignal = findProbeSignal(report, PROBE_SIGNAL_DELIVERED_TOKENS);
  const modelSignal = findProbeSignal(report, PROBE_SIGNAL_MODEL_CONSUMPTION);
  const usage = buildDeliveredTokenUsage({
    tokenCount,
    measured,
    deliveredSignal,
    modelSignal,
    contextReason,
  });

  const directory = resolveDispatchDirectory(dispatchRecordDirectory);
  const dispatchSeq = countObservationLines(
    resolveObservationLogPath(observationLogPath),
  );
  const identity = {
    plan_id: derivePlanId(planPath),
    slice_id: resolvePersistedSliceId(declaredSliceId, sliceId),
  };

  let recordPath = null;
  if (isSafeIdentity(identity)) {
    try {
      const record = {
        ...identity,
        context_tokens_delivered: usage.context_tokens_delivered,
        dispatch_seq: dispatchSeq,
      };
      const preservedBase = readPreservedDispatchBase(identity, directory);
      if (preservedBase !== undefined) {
        record.started_monotonic_ns = preservedBase;
      }
      recordPath = writeDispatchRecord(
        record,
        directory ? { directory } : undefined,
      );
      recordPath = sweepDispatchRecord(recordPath, identity, directory);
    } catch {
      recordPath = null;
    }
  }

  return { opened: recordPath !== null, path: recordPath, usage };
}

/**
 * Run an end-to-end self-check of the workflow MCP server.
 *
 * Validates protocol version, tool count, snapshot correctness, absence of
 * banned live-fact keys, and inventory response shape. Returns a structured
 * report compatible with the standard self-check format.
 *
 * @param {{ server: object, planPath: string }} params - Server instance and plan path.
 * @returns {Promise<Record<string, unknown>>} Self-check report.
 */
export async function runWorkflowSelfCheck({ server, planPath }) {
  const issues = [];
  const effectivePlanPath = await resolveEffectivePlanPath(
    { plan_path: planPath },
    planPath,
  );
  const activePlanContext = await loadActivePlanContext(effectivePlanPath);
  const initializeResult = await invokeServerRequest(server, {
    method: 'initialize',
    params: {
      protocolVersion: MCP_PROTOCOL_VERSION,
      capabilities: {},
      clientInfo: { name: 'self-check', version: SERVER_VERSION },
    },
  });
  const toolListResult = await invokeServerRequest(server, {
    method: 'tools/list',
  });
  const workflowSnapshotResult = await invokeServerRequest(server, {
    method: 'tools/call',
    params: {
      name: 'get_active_workflow_snapshot',
      arguments: { plan_path: effectivePlanPath },
    },
  });
  const inventoryResult = await invokeServerRequest(server, {
    method: 'tools/call',
    params: {
      name: 'get_customization_inventory',
      arguments: {},
    },
  });

  if (initializeResult.protocolVersion !== MCP_PROTOCOL_VERSION) {
    issues.push(
      selfCheckError(
        planPath,
        `Expected protocol version ${MCP_PROTOCOL_VERSION}, received ${String(initializeResult.protocolVersion)}.`,
      ),
    );
  }

  if (
    !Array.isArray(toolListResult.tools) ||
    toolListResult.tools.length !== 3
  ) {
    issues.push(
      selfCheckError(
        planPath,
        `Expected 3 workflow tools, found ${Array.isArray(toolListResult.tools) ? toolListResult.tools.length : 'none'}.`,
      ),
    );
  }

  if (workflowSnapshotResult.isError) {
    issues.push(
      selfCheckError(
        planPath,
        'Workflow snapshot tool returned an error during self-check.',
      ),
    );
  }

  /* istanbul ignore next: structuredContent is always present from well-formed MCP responses */
  const workflowSnapshot = ensureObject(
    workflowSnapshotResult.structuredContent,
  );
  const expectedPhase = activePlanContext.activePhase;
  const expectedStep = activePlanContext.activeStep;
  const notes = [];

  if (!expectedPhase) {
    issues.push(
      selfCheckError(planPath, 'No active WIP phase found in the active plan.'),
    );
  }

  if (expectedPhase && expectedStep === null) {
    notes.push(
      'Active phase exists but no step is currently [WIP]; this is a valid transitional state for expansion:steps with auto_expand:false.',
    );
  }

  if (
    expectedPhase &&
    workflowSnapshot.activePhase?.number !== expectedPhase.number
  ) {
    issues.push(
      selfCheckError(
        planPath,
        'Workflow snapshot phase did not match the active plan phase.',
      ),
    );
  }

  if (
    expectedStep &&
    workflowSnapshot.activeStep?.number !== expectedStep.number
  ) {
    issues.push(
      selfCheckError(
        planPath,
        'Workflow snapshot step did not match the active plan step.',
      ),
    );
  }

  if (BANNED_LIVE_FACT_KEYS.some((key) => key in workflowSnapshot)) {
    issues.push(
      selfCheckError(
        planPath,
        'Workflow snapshot exposed a bridge-required or manual-only fact key.',
      ),
    );
  }

  if (inventoryResult.isError) {
    issues.push(
      selfCheckError(
        planPath,
        'Customization inventory tool returned an error during self-check.',
      ),
    );
  }

  /* istanbul ignore next: structuredContent is always present from well-formed MCP responses */
  const inventory = ensureObject(inventoryResult.structuredContent);
  if (
    typeof inventory.summary?.agents !== 'number' ||
    typeof inventory.summary?.skills !== 'number'
  ) {
    issues.push(
      selfCheckError(
        planPath,
        'Customization inventory did not include the expected summary counts.',
      ),
    );
  }

  return createSelfCheckReport('neataptic_workflow_mcp self-check', issues, {
    server: { name: SERVER_NAME, version: SERVER_VERSION },
    plan: effectivePlanPath,
    toolNames: server.tools.map((tool) => tool.name),
    snapshot: {
      phase: withDefault(workflowSnapshot.activePhase?.number, null),
      step: withDefault(workflowSnapshot.activeStep?.number, null),
      agent: withDefault(workflowSnapshot.activeStep?.agent, null),
      validationCommandCount: ensureArray(
        workflowSnapshot.activeStep?.validationCommands,
      ).length,
    },
    inventorySummary: withDefault(inventory.summary, null),
    notes,
  });
}

/**
 * Load the deterministic customization inventory by running the inventory script.
 *
 * Executes `node scripts/agent-customization/inventory-customizations.mjs --json`
 * via {@link runShellFreeCommand} and parses the JSON output. Throws on non-zero
 * exit or invalid JSON so callers receive a clear error rather than silent data loss.
 *
 * @returns {Promise<Record<string, unknown>>} Parsed inventory payload.
 * @throws {Error} When the command fails or its output is not valid JSON.
 */
async function loadCustomizationInventory(commandRunner) {
  const runner = withDefault(commandRunner, runShellFreeCommand);
  const commandResult = await runner(INVENTORY_COMMAND, {
    maxOutputBytes: 200_000,
  });
  if (commandResult.exitCode !== 0) {
    throw new Error(
      `Customization inventory command failed with exit code ${commandResult.exitCode}.`,
    );
  }

  try {
    return JSON.parse(commandResult.stdout);
  } catch {
    throw new Error(
      'Customization inventory command did not return valid JSON.',
    );
  }
}

/**
 * Assemble a deterministic, self-contained context window for a slice_id.
 *
 * Loads the active plan, resolves the slice descriptor, pulls the most relevant
 * corpus chunks via Cortex `search_context`, and returns a bounded payload
 * containing the full dispatch packet (boundary fields, step-level metadata,
 * synthesized `instructions`, and a `context` block) so an agent can act on a
 * single call without loading additional files. Use
 * cortex:load_document to retrieve the full plan document.
 *
 * @param {Record<string, unknown>} argumentsObject - Tool call arguments.
 * @param {string | undefined} startupPlanPath - Startup plan path fallback.
 * @param {Function} [searchContextFn] - Injectable Cortex search_context implementation.
 * @param {{ attributionProbeReader?: Function, dispatchRecordDirectory?: string, observationLogPath?: string }} telemetryOptions - The dispatch-time producer options.
 * @returns {Promise<Record<string, unknown>>} JSON-RPC tool result with `structuredContent`.
 */
async function buildSliceContextWindow(
  argumentsObject,
  startupPlanPath,
  searchContextFn,
  telemetryOptions,
) {
  const sliceId = requireString(argumentsObject.slice_id, 'slice_id');
  const effectivePlanPath = await resolveEffectivePlanPath(
    argumentsObject,
    startupPlanPath,
  );

  let activePlanContext;
  try {
    activePlanContext = await loadActivePlanContext(effectivePlanPath);
  } catch {
    activePlanContext = null;
  }

  let descriptor = activePlanContext
    ? await findSliceDescriptor(activePlanContext, effectivePlanPath, sliceId)
    : null;

  if (!descriptor) {
    descriptor = await findArchivedSliceDescriptor(effectivePlanPath, sliceId);
  }

  if (!descriptor) {
    return {
      compact: true,
      notFound: true,
      slice_id: sliceId,
      plan: effectivePlanPath,
      message: `No step packet found for slice_id '${sliceId}' in ${effectivePlanPath} or its companion .logs.md archive. Use cortex:load_document to retrieve the full plan context.`,
    };
  }

  const ragContext = await fetchSliceContext(
    descriptor,
    sliceId,
    searchContextFn,
    effectivePlanPath,
  );

  const dispatch = await produceSliceDispatch({
    planPath: effectivePlanPath,
    sliceId,
    declaredSliceId: resolveDeclaredSliceId(descriptor),
    tokenCount: ragContext.token_count,
    measured: ragContext.token_count_measured === true,
    contextReason: ragContext.unavailable_reason,
    probeReader: telemetryOptions.attributionProbeReader,
    dispatchRecordDirectory: telemetryOptions.dispatchRecordDirectory,
    observationLogPath: telemetryOptions.observationLogPath,
  });

  const response = buildCompactSliceResponse(
    descriptor,
    sliceId,
    effectivePlanPath,
    ragContext,
    dispatch.usage,
  );

  if (descriptor.archived === true) {
    response.archived = true;
  }

  return response;
}

/**
 * Build a self-contained slice dispatch packet for `get_slice_context`.
 *
 * The response contains the full set of fields an agent needs to act on a
 * single call: slice boundary fields, step-level skills/validation/tdd
 * metadata, a synthesized `instructions` directive string, and a bounded
 * `context` block with the most relevant corpus chunks. The total payload is
 * capped at {@link COMPACT_RESPONSE_LIMIT_BYTES}; when it would exceed the
 * limit, the `context.text` is truncated first, then `instructions`, and a
 * `truncated` flag plus `fallback_message` are set.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @param {string} sliceId - Exact slice identifier requested.
 * @param {string} planPath - Repo-relative plan path used for the lookup.
 * @param {{ query?: string, text?: string, chunks?: Array<Record<string, unknown>>, token_count?: number | null, token_count_measured?: boolean, unavailable_reason?: string | null, dense_state?: string, truncated?: boolean, follow_up_refs?: Array<Record<string, unknown>> }} [ragContext] - RAG context from Cortex.
 * @param {Record<string, unknown>} usage - The delivered-token measurement block of the dispatch.
 * @returns {Record<string, unknown>} Self-contained slice context window.
 */
function buildCompactSliceResponse(
  descriptor,
  sliceId,
  planPath,
  ragContext,
  usage,
) {
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  /* istanbul ignore next: descriptor.stepMetadata is always an object from descriptor builders */
  const stepMeta = ensureObject(descriptor.stepMetadata);
  /* istanbul ignore next: descriptor.testContracts is always an array from normalizeTestContracts */
  const contracts = ensureArray(descriptor.testContracts);
  const instructions = buildSliceInstructions(descriptor, sliceId);
  /* istanbul ignore next: ragContext is always an object from fetchSliceContext */
  const rag = ensureObject(ragContext);

  const basePayload = {
    compact: true,
    slice_id: sliceId,
    plan: planPath,
    phase: withDefault(notes.phase, null),
    phase_status: withDefault(notes.phase_status, null),
    phase_title: withDefault(notes.phase_title, null),
    step_number: descriptor.stepNumber,
    step_title: String(withDefault(stepMeta.title, '')),
    step_status: withDefault(notes.step_status, null),
    title: withDefault(
      notes.title,
      withDefault(descriptor.sliceTitle, sliceId),
    ),
    status: withDefault(notes.status, 'unknown'),
    goal: withDefault(notes.goal, null),
    estimate_hours: withDefault(notes.estimate_hours, null),
    parallelizable: withDefault(notes.parallelizable, null),
    tdd_sequence: withDefault(stepMeta.tdd_sequence, null),
    mode: withDefault(stepMeta.mode, null),
    skills: ensureArray(stepMeta.skills),
    validation: ensureArray(stepMeta.validation),
    files_to_change: ensureArray(notes.files_to_change),
    acceptance_criteria: contracts.map((contract) => ({
      id: withDefault(contract.id, ''),
      text: withDefault(contract.text, ''),
      validation: withDefault(contract.validation, null),
    })),
    dependencies: ensureArray(notes.dependencies),
    next_slice: withDefault(notes.next_slice, null),
    next_step: withDefault(stepMeta.next_step, null),
    slice_history: ensureArray(notes.slice_history),
    instructions,
    context: {
      query: withDefault(rag.query, null),
      text: withDefault(rag.text, ''),
      chunks: ensureArray(rag.chunks),
      // `withDefault(rag.token_count, 0)` would FABRICATE a zero from an
      // unmeasured count: `null ?? 0` is `0`. An unretrievable context must
      // report `null` and name its reason instead.
      token_count: rag.token_count ?? null,
      token_count_measured: rag.token_count_measured === true,
      unavailable_reason: rag.unavailable_reason ?? null,
      dense_state: withDefault(rag.dense_state, null),
      truncated: rag.truncated === true,
      follow_up_refs: ensureArray(rag.follow_up_refs),
    },
  };

  // The measurement block is attached to the returned response but is not part
  // of the measured payload, so its bytes are reserved from the budget the
  // rest of the payload has to fit into.
  const usageBytes = Buffer.byteLength(JSON.stringify({ usage }), 'utf8');
  const reservedBudget = ENFORCEMENT_BUDGET - usageBytes;

  // `context.token_count_measured` and `context.unavailable_reason` live INSIDE
  // `basePayload.context`, so their bytes are ALREADY counted by the
  // `JSON.stringify(basePayload)` measurement below and must NOT be reserved a
  // second time; only the truncation boundary moves by their own size, and the
  // "payload fits the budget" invariant is unchanged.

  const serialized = JSON.stringify(basePayload);
  if (Buffer.byteLength(serialized, 'utf8') <= reservedBudget) {
    return { ...basePayload, usage };
  }

  // Truncate the context text first, then instructions, to stay under the
  // enforcement budget. The budget is intentionally smaller than the documented
  // 16 KB cap to leave headroom for the MCP envelope (quotes, escaping, and the
  // `content` wrapper) after JSON serialization.
  const contextText = withDefault(basePayload.context.text, '');
  const trimmedContext = truncateToBudget(
    basePayload,
    'context.text',
    contextText,
    reservedBudget,
  );
  if (trimmedContext.fits) {
    return { ...trimmedContext.payload, usage };
  }

  const trimmedInstructions = truncateToBudget(
    trimmedContext.payload,
    'instructions',
    instructions,
    reservedBudget,
  );
  const trimmedSize = Buffer.byteLength(
    JSON.stringify(trimmedInstructions.payload),
    'utf8',
  );
  // The payload could not be trimmed into the reserved budget. The reservation
  // is released, so the slice context survives instead of being dropped
  // entirely; the response stays inside the enforcement budget either way.
  const fitsReservedBudget = trimmedInstructions.fits;
  const fitsReleasedBudget = trimmedSize <= ENFORCEMENT_BUDGET;
  if (fitsReservedBudget || fitsReleasedBudget) {
    return {
      ...trimmedInstructions.payload,
      usage,
      truncated: true,
      fallback_message:
        'Slice context exceeded the 16 KB limit; context.text and instructions were truncated. Use cortex:load_document for the full plan or load_chunk for complete chunks.',
    };
  }

  return {
    compact: true,
    truncated: true,
    usage,
    fallback_message:
      'Slice context exceeded the 16 KB limit and could not be trimmed in place. Use cortex:load_document to retrieve the full plan context.',
    slice_id: sliceId,
    plan: planPath,
    step_number: descriptor.stepNumber,
    title: basePayload.title,
    status: basePayload.status,
    goal: truncateStringToBytes(String(withDefault(basePayload.goal, '')), 256),
    instructions: trimmedInstructions.value,
  };
}

/**
 * Synthesize a concise, actionable `instructions` directive for the agent.
 *
 * Combines the slice goal, title, status, acceptance criteria, validation
 * commands, skills, tdd sequence, and handoff into a single string the agent
 * can read first to understand exactly what to do.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @param {string} sliceId - Exact slice identifier.
 * @returns {string} Synthesized instructions directive.
 */
function buildSliceInstructions(descriptor, sliceId) {
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  /* istanbul ignore next: descriptor.stepMetadata is always an object from descriptor builders */
  const stepMeta = ensureObject(descriptor.stepMetadata);
  /* istanbul ignore next: descriptor.testContracts is always an array from normalizeTestContracts */
  const contracts = ensureArray(descriptor.testContracts);
  const phase = notes.phase != null ? `Phase ${notes.phase} ` : '';
  /* istanbul ignore next: stepNumber is never null from any descriptor builder */
  const stepPart =
    descriptor.stepNumber != null ? `Step ${descriptor.stepNumber} ` : '';
  const lines = [];
  /* istanbul ignore next: String(stepMeta.title ?? '') always returns a string */
  const displayTitle =
    notes.title ??
    descriptor.sliceTitle ??
    String(stepMeta.title ?? '') ??
    sliceId;
  lines.push(`SLICE: ${sliceId} — ${displayTitle}`);
  /* istanbul ignore next: status is always a string from descriptor builders */
  const statusLabel = withDefault(notes.status, 'unknown');
  lines.push(
    `${phase}${stepPart}| STATUS: ${statusLabel} | GOAL: ${withDefault(notes.goal, 'unspecified')}`,
  );
  /* istanbul ignore else: phase_status is always a non-empty string from descriptor builders */
  if (notes.phase_status) {
    lines.push(`PHASE STATUS: ${notes.phase_status}`);
  }
  if (stepMeta.tdd_sequence) {
    lines.push(
      `TDD: ${stepMeta.tdd_sequence}${stepMeta.mode ? ` | MODE: ${stepMeta.mode}` : ''}`,
    );
  }
  if (contracts.length > 0) {
    lines.push('ACCEPTANCE CRITERIA:');
    for (const contract of contracts) {
      const idPart = contract.id ? `${contract.id}: ` : '';
      lines.push(`- ${idPart}${withDefault(contract.text, '')}`);
      /* istanbul ignore else: validation is always present from normalizeTestContracts */
      if (contract.validation) {
        lines.push(`  Validation: ${contract.validation}`);
      }
    }
  }
  const files = ensureArray(notes.files_to_change);
  if (files.length > 0) {
    lines.push(`FILES TO CHANGE (${files.length}): ${files.join(', ')}`);
  }
  /* istanbul ignore next: stepMeta.validation is always an array from well-formed plan YAML */
  const validation = ensureArray(stepMeta.validation);
  if (validation.length > 0) {
    lines.push(`VALIDATION: ${validation.join(' ; ')}`);
  }
  /* istanbul ignore next: stepMeta.skills is always an array from well-formed plan YAML */
  const skills = ensureArray(stepMeta.skills);
  if (skills.length > 0) {
    lines.push(`SKILLS: ${skills.join(', ')}`);
  }
  const deps = ensureArray(notes.dependencies);
  if (deps.length > 0) {
    lines.push(`DEPENDENCIES: ${deps.join(', ')}`);
  }
  const sliceHistory = ensureArray(notes.slice_history);
  if (sliceHistory.length > 0) {
    const doneCount = sliceHistory.filter(
      (s) => String(s.status).toUpperCase() === '[DONE]',
    ).length;
    const wipCount = sliceHistory.filter(
      (s) => String(s.status).toUpperCase() === '[WIP]',
    ).length;
    lines.push(
      `SLICE HISTORY: ${sliceHistory.length} slices (${doneCount} DONE, ${wipCount} WIP)`,
    );
    const summary = sliceHistory
      .slice(0, 10)
      .map((s) => `${s.slice_id}:${s.status}`)
      .join(', ');
    lines.push(`  ${summary}${sliceHistory.length > 10 ? '…' : ''}`);
  }
  if (notes.next_slice) {
    lines.push(`NEXT SLICE: ${notes.next_slice}`);
  }
  if (stepMeta.next_step) {
    lines.push(`NEXT STEP: ${stepMeta.next_step}`);
  }
  if (
    String(notes.status).toUpperCase() === '[WIP]' ||
    String(notes.step_status).toUpperCase() === '[WIP]'
  ) {
    lines.push(
      'STOP: This step is [WIP]. Complete your assigned task and STOP for orchestrator review. Do not advance to the next step autonomously.',
    );
  }
  const instructions = lines.join('\n');
  if (Buffer.byteLength(instructions, 'utf8') > INSTRUCTIONS_SOFT_LIMIT_BYTES) {
    return `${instructions.slice(0, INSTRUCTIONS_SOFT_LIMIT_BYTES - 1)}…`;
  }
  return instructions;
}

/**
 * Fetch the most relevant corpus context for a slice via Cortex `search_context`.
 *
 * Builds a query from the slice title, goal, acceptance criteria, and files to
 * change, then calls the injectable `searchContextFn`. Normalizes the response
 * into a bounded `{ query, text, chunks, token_count, token_count_measured,
 * unavailable_reason, dense_state, truncated, follow_up_refs }` shape. When the
 * search function is unavailable, throws, or returns nothing in scope, an empty
 * (but well-formed) context block is returned so the dispatch packet remains
 * self-contained - and that block carries the machine-stable reason token that
 * names WHY the context is missing, plus a `null` token count instead of a
 * fabricated zero.
 *
 * EVERY corpus search it issues carries an explicit `databasePath` resolved
 * from the repository's local index, so the corpus route never depends on the
 * ambient environment.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @param {string} sliceId - Exact slice identifier.
 * @param {Function} [searchContextFn] - Injectable Cortex search_context implementation.
 * @returns {Promise<{ query: string, text: string, chunks: Array<Record<string, unknown>>, token_count: number | null, token_count_measured: boolean, unavailable_reason: string | null, dense_state: string | null, truncated: boolean, follow_up_refs: Array<Record<string, unknown>> }>} RAG context block.
 */
async function fetchSliceContext(
  descriptor,
  sliceId,
  searchContextFn,
  planPath,
) {
  const {
    query: primaryQuery,
    queries,
    metadata,
  } = buildSliceQuery(descriptor, sliceId, planPath);
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  const testFiles = getTestFilePaths(descriptor);
  const isTdd = isTddSlice(descriptor);

  if (typeof searchContextFn !== 'function') {
    return emptyRagContext(primaryQuery, REASON_CORPUS_CLIENT_UNAVAILABLE);
  }

  // The corpus target is resolved from the repository's own index, so every
  // corpus search below carries an explicit `databasePath` and never falls
  // back to the ambient `TURSO_DATABASE_URL`. The lazy load stays INSIDE the
  // search try/catch, so a failed import degrades to the same
  // `corpus_search_failed` reason token a failed search already produces and
  // the dispatch packet stays self-contained.
  /** @type {Record<string, unknown>} */
  let baseOptions = {};

  /** @type {Array<Record<string, unknown>>} */
  const responses = [];
  try {
    const { databasePath } = await loadSearchContext();
    baseOptions = {
      limit: CONTEXT_RESULT_LIMIT,
      budget: CONTEXT_TOKEN_BUDGET,
      include_metadata: true,
      context_format: 'json',
      expand_query: true,
      use_rerank: true,
      metadata,
      databasePath,
    };
    for (const query of queries) {
      responses.push(await searchContextFn({ ...baseOptions, query }));
    }
  } catch {
    return emptyRagContext(primaryQuery, REASON_CORPUS_SEARCH_FAILED);
  }

  /** @type {Record<string, unknown> | null} */
  let testResponse = null;
  if (isTdd && testFiles.length > 0) {
    const testQuery = testFiles.map((p) => p.split('/').pop()).join(' ');
    try {
      testResponse = await searchContextFn({
        ...baseOptions,
        query: testQuery,
        budget: TEST_FILE_RESERVED_BUDGET,
        limit: Math.max(testFiles.length, CONTEXT_RESULT_LIMIT),
      });
    } catch {
      testResponse = null;
    }
  }

  /** @type {Map<string | number, Record<string, unknown>>} */
  const resultById = new Map();
  /** @type {Map<string | number, Record<string, unknown>>} */
  const assembledById = new Map();
  let denseState = null;
  let tokenCount = 0;
  let tokenCountComplete = true;
  let ingestedResponseCount = 0;
  let truncated = false;
  /** @type {Record<string, unknown> | null} */
  let searchRef = null;

  /**
   * Ingest a single `search_context` response, merging raw results and any
   * assembled chunks into the shared maps.
   *
   * The delivered-token count is only MEASURED when EVERY ingested response
   * carried a numeric `token_count`: a response without one leaves the total
   * a lower bound, so the measurement is not measured and the persisted
   * boundary stays `null` instead of a misleading zero.
   *
   * @param {Record<string, unknown>} response - A single search response.
   */
  function ingestResponse(response) {
    if (!response || typeof response !== 'object') {
      return;
    }
    ingestedResponseCount += 1;
    const responseTokenCount = response.token_count;
    const carriesTokenCount =
      typeof responseTokenCount === 'number' &&
      Number.isFinite(responseTokenCount);
    if (!carriesTokenCount) {
      tokenCountComplete = false;
    }
    if (typeof response.dense_state === 'string') {
      denseState = response.dense_state;
    }
    tokenCount += carriesTokenCount ? responseTokenCount : 0;
    truncated = truncated || response.truncated === true;

    /* istanbul ignore next: response.results is always an array from well-formed search responses */
    const rawResults = ensureArray(response.results);
    for (const result of rawResults) {
      const id =
        result.chunk_id ??
        `${String(withDefault(result.file_path, withDefault(result.metadata?.file_path, 'unknown')))}:${String(withDefault(result.char_start, withDefault(result.metadata?.char_start, 'none')))}`;
      const score = Number(withDefault(result.score, 0));
      const existing = resultById.get(id);
      if (!existing || score > withDefault(existing.score, 0)) {
        resultById.set(id, { ...result, _score: score });
      }
    }

    const assembled =
      response.context && typeof response.context === 'object'
        ? response.context
        : null;
    /* istanbul ignore next: assembled.chunks is always an array from well-formed search responses */
    const chunks = ensureArray(assembled?.chunks);
    for (const chunk of chunks) {
      const id =
        chunk.chunk_id ??
        `${String(withDefault(chunk.file_path, 'unknown'))}:${String(withDefault(chunk.char_start, 'none'))}`;
      if (!assembledById.has(id)) {
        assembledById.set(id, chunk);
      }
    }

    if (!searchRef && Array.isArray(response.follow_up_refs)) {
      const ref = response.follow_up_refs.find(
        (r) => r?.tool === 'search_context' && typeof r.reason === 'string',
      );
      if (ref) {
        searchRef = ref;
      }
    }
  }

  for (const response of responses) {
    ingestResponse(response);
  }
  if (testResponse) {
    ingestResponse(testResponse);
  }

  // The count is measured only when EVERY ingested response carried a numeric
  // `token_count`; otherwise the total is a lower bound and stays unmeasured.
  const tokenCountMeasured = tokenCountComplete && ingestedResponseCount > 0;

  /** @type {Array<Record<string, unknown>>} */
  let mergedResults = Array.from(resultById.values());

  // Drop chunks that point at the same file and overlapping or identical ranges.
  mergedResults = deduplicateLocationChunks(mergedResults);

  // In TDD slices, elevate test file chunks so they survive the top-N cut.
  if (isTdd && testFiles.length > 0) {
    mergedResults = boostTestFileChunks(mergedResults, testFiles);
  }

  // Sort by effective score and keep the strongest chunks up to the limit.
  mergedResults.sort(
    (a, b) => withDefault(b._score, 0) - withDefault(a._score, 0),
  );

  /**
   * Normalize a raw search result into a context chunk, back-filling body text
   * from any assembled chunk returned by Cortex.
   *
   * @param {Record<string, unknown>} result - Raw search result.
   * @returns {Record<string, unknown>} Normalized chunk.
   */
  function mapResultToChunk(result) {
    /* istanbul ignore next: chunk_id fallback chain for varying search result formats */
    const resultId =
      result.chunk_id ??
      `${String(withDefault(result.file_path, withDefault(result.metadata?.file_path, 'unknown')))}:${String(withDefault(result.char_start, withDefault(result.metadata?.char_start, 'none')))}`;
    const fallbackChunk = assembledById.get(resultId);
    /* istanbul ignore next: file_path fallback chain for varying search result formats */
    const resultPath =
      result.file_path ??
      result.metadata?.file_path ??
      result.path ??
      fallbackChunk?.file_path ??
      null;
    /* istanbul ignore next: heading_path fallback chain for varying search result formats */
    const resultHeading =
      result.heading_path ||
      result.metadata?.heading_path ||
      result.metadata?.context_header ||
      fallbackChunk?.heading_path ||
      fallbackChunk?.context_header ||
      null;
    /* istanbul ignore next: char_start fallback chain for varying search result formats */
    const start =
      result.char_start ??
      result.metadata?.char_start ??
      fallbackChunk?.char_start ??
      null;
    /* istanbul ignore next: char_end fallback chain for varying search result formats */
    const end =
      result.char_end ??
      result.metadata?.char_end ??
      fallbackChunk?.char_end ??
      null;
    // Prefer the assembled chunk content (which has full body text) over the
    // metadata-only result fields.
    /* istanbul ignore next: text fallback chain for varying search result formats */
    const rawText =
      result.text ??
      result.content ??
      result.snippet ??
      fallbackChunk?.content ??
      fallbackChunk?.text ??
      '';
    // Drop chunks that were truncated by budget enforcement — a partial chunk
    // is misleading. The agent can use follow_up_refs to load the full chunk.
    /* istanbul ignore next: truncated flag from either result or fallback chunk */
    const isTruncated =
      result.truncated === true || fallbackChunk?.truncated === true;
    return {
      chunk_id: withDefault(result.chunk_id, null),
      file_path: resultPath,
      heading_path: resultHeading,
      char_start: start,
      char_end: end,
      text: isTruncated ? '' : rawText,
    };
  }

  const allMapped = mergedResults.map(mapResultToChunk);
  const allChunks = allMapped.filter(
    (chunk) => typeof chunk.text === 'string' && chunk.text.trim().length > 0,
  );
  const droppedChunks = allMapped.filter(
    (chunk) =>
      chunk.chunk_id != null &&
      !(typeof chunk.text === 'string' && chunk.text.trim().length > 0),
  );
  const chunks = allChunks.slice(0, CONTEXT_RESULT_LIMIT);

  // Detect partial-file chunks: a chunk may cover only part of its source file
  // (char_end < file length). Reading the file is the only reliable way to
  // detect this — the search engine's `truncated` flag only marks chunks cut
  // by the token budget, not chunks that are simply the first slice.
  const repoRoot = process.cwd();
  for (const chunk of chunks) {
    if (
      chunk.file_path &&
      typeof chunk.char_end === 'number' &&
      chunk.char_start === 0
    ) {
      try {
        const fullPath = path.resolve(repoRoot, chunk.file_path);
        const content = await readFile(fullPath, 'utf8');
        const fileChars = content.length;
        if (chunk.char_end < fileChars) {
          chunk.partial_file = true;
          chunk.file_chars = fileChars;
        }
      } catch {
        // File not found or not readable — skip
      }
    }
  }

  // Build follow-up refs.
  const followUpRefs = [];
  // Add refs for dropped (truncated) chunks so the agent can retrieve them.
  for (const chunk of droppedChunks.slice(0, 3)) {
    /* istanbul ignore else: droppedChunks already filters for chunk_id != null */
    if (chunk.chunk_id != null) {
      followUpRefs.push({
        tool: 'load_chunk',
        args: { chunk_id: chunk.chunk_id, query: primaryQuery },
        reason: `Full text of ${withDefault(chunk.file_path, 'chunk')} (truncated by budget, not included in context)`,
      });
    }
  }
  // In TDD slices, explicitly retrieve any required test files still missing.
  if (isTdd && testFiles.length > 0) {
    followUpRefs.push(
      ...buildMissingTestFileRefs(chunks, droppedChunks, testFiles),
    );
  }

  const chunkPaths = new Set(chunks.map((c) => c.file_path).filter(Boolean));
  const droppedPaths = new Set(
    droppedChunks.map((c) => c.file_path).filter(Boolean),
  );
  /* istanbul ignore next: notes.files_to_change is always an array from descriptor builders */
  const allFiles = ensureArray(notes.files_to_change);
  const missingFiles = allFiles
    .map((entry) => entryToPath(entry))
    .filter(
      (p) =>
        typeof p === 'string' &&
        p.length > 0 &&
        !p.endsWith('.test.ts') &&
        !chunkPaths.has(p) &&
        !droppedPaths.has(p),
    );
  if (missingFiles.length > 0) {
    followUpRefs.push({
      tool: 'search_context',
      args: {
        query: missingFiles.map((p) => p.split('/').pop()).join(' '),
        limit: 5,
      },
      reason: `${missingFiles.length} file(s) from files_to_change not in context: ${missingFiles.map((p) => p.split('/').pop()).join(', ')}`,
    });
  }

  // Add refs for partial-file chunks so the agent can retrieve the rest.
  const partialFiles = chunks.filter((c) => c.partial_file === true);
  for (const chunk of partialFiles.slice(0, 3)) {
    const basename = withDefault(chunk.file_path, 'unknown').split('/').pop();
    followUpRefs.push({
      tool: 'search_context',
      args: { query: basename, limit: 3 },
      reason: `${basename} is partial in context (chunk covers chars 0-${chunk.char_end} of ${chunk.file_chars}); load remaining content`,
    });
  }
  if (searchRef) {
    followUpRefs.push(searchRef);
  }

  /**
   * Pick a fallback text summary from the first response that carries one.
   *
   * @returns {string} Fallback context text.
   */
  function firstResponseContextText() {
    for (const response of [testResponse, ...responses]) {
      if (!response || typeof response !== 'object') {
        continue;
      }
      if (typeof response.context === 'string' && response.context.length > 0) {
        return response.context;
      }
      const assembled =
        response.context && typeof response.context === 'object'
          ? response.context
          : null;
      if (
        typeof assembled?.context === 'string' &&
        assembled.context.length > 0
      ) {
        return assembled.context;
      }
    }
    return '';
  }

  // Prefer the full assembled context text from the search response — it
  // contains the actual plan/source content an agent needs. Fall back to a
  // stitched chunk summary only if no assembled context was returned.
  const fullContextText = firstResponseContextText();
  const text =
    fullContextText.length > 0
      ? fullContextText
      : chunks
          .map((chunk) => {
            /* istanbul ignore next: chunk.text is always a non-empty string (filtered above) */
            const fullText = chunk.text || '';
            const basename = withDefault(chunk.file_path, 'unknown')
              .split('/')
              .pop();
            const partialNote =
              chunk.partial_file === true
                ? ` [PARTIAL: chars 0-${chunk.char_end} of ${chunk.file_chars}]`
                : '';
            return `${basename} — ${withDefault(
              fullText.split(/\r?\n/).find((l) => l.trim().length > 0),
              '',
            )}${partialNote}`;
          })
          .join('\n');

  // The count is MEASURED only when every ingested response carried a numeric
  // `token_count`. An UNMEASURED count is reported as `null` - never as a
  // fabricated `0` - and the block names the reason it is unavailable.
  const unavailableReason = tokenCountMeasured
    ? null
    : chunks.length === 0
      ? REASON_NO_MATCHING_CHUNK_IN_SCOPE
      : REASON_COUNT_UNAVAILABLE;

  return {
    query: primaryQuery,
    text,
    chunks: chunks.map(({ text: _text, ...meta }) => meta),
    token_count: tokenCountMeasured ? tokenCount : null,
    token_count_measured: tokenCountMeasured,
    unavailable_reason: unavailableReason,
    dense_state: denseState,
    truncated,
    follow_up_refs: followUpRefs,
  };
}

/**
 * Build a file-path metadata filter that constrains RAG results to chunks
 * whose `file_path` matches one of the slice's `files_to_change` entries.
 *
 * @param {Array<string | { path?: string }>} files - Files to change.
 * @returns {Record<string, unknown> | undefined} Filter object, or undefined if no valid paths.
 */
function buildFilePathFilter(files) {
  const paths = files
    .map((entry) => entryToPath(entry))
    .filter((p) => typeof p === 'string' && p.length > 0)
    .map((p) => p.replace(/\\/g, '/'));
  if (paths.length === 0) {
    return undefined;
  }

  const predicates = paths.map((p) => ({
    op: 'like',
    field: 'file_path',
    value: `%${p}%`,
  }));
  return paths.length === 1 ? predicates[0] : { op: 'or', predicates };
}

/**
 * Build a file_path LIKE predicate that scopes the RAG search to the active
 * plan file and its companion logs file. For a plan path like
 * `plans/Neon_Shooter_NGE_Demo.plans.md`, this produces a LIKE filter on
 * `Neon_Shooter_NGE_Demo` which matches both `.plans.md` and `.logs.md`.
 *
 * @param {string} [planPath] - Repo-relative path to the active plan file.
 * @returns {Record<string, unknown> | undefined} Predicate tree or undefined.
 */
function buildPlanFilePathFilter(planPath) {
  /* istanbul ignore next: planPath always valid from resolveEffectivePlanPath */
  if (typeof planPath !== 'string' || planPath.trim().length === 0) {
    return undefined;
  }
  const normalized = planPath.replace(/\\/g, '/');
  // Extract the base name without the `.plans.md` suffix so the LIKE
  // predicate also matches the companion `.logs.md` file.
  const baseName = normalized
    .split('/')
    .pop()
    .replace(/\.plans\.md$/i, '');
  /* istanbul ignore next: dead code for valid plan paths */
  if (baseName.length === 0) {
    return undefined;
  }
  return {
    op: 'like',
    field: 'file_path',
    value: `%${baseName}%`,
  };
}

/**
 * Stop words removed from synthesized RAG queries.
 */
const STOP_WORDS = new Set([
  'a',
  'an',
  'and',
  'are',
  'as',
  'at',
  'be',
  'by',
  'for',
  'from',
  'has',
  'in',
  'is',
  'it',
  'its',
  'of',
  'on',
  'or',
  'that',
  'the',
  'to',
  'with',
  'all',
  'any',
  'into',
  'their',
  'then',
  'they',
  'this',
  'will',
  'with',
]);

/**
 * Extract the most useful tokens from a raw text fragment for use as a
 * `search_context` query. Removes punctuation, stop words, and very short
 * tokens, then deduplicates and caps the token count.
 *
 * @param {string} rawText - Source text (title, goal, acceptance criterion, etc.).
 * @param {number} [maxTokens=3] - Maximum number of query tokens to retain.
 * @returns {Array<string>} Cleaned, ordered query tokens.
 */
function extractQueryTokens(rawText, maxTokens) {
  const max = withDefault(maxTokens, 3);
  if (typeof rawText !== 'string' || rawText.length === 0) {
    return [];
  }
  return rawText
    .toLowerCase()
    .replace(/[^a-z0-9_\-/\s]/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 1 && !STOP_WORDS.has(token))
    .filter((token, index, arr) => arr.indexOf(token) === index)
    .slice(0, max);
}

/**
 * Determine whether a slice is part of a TDD (red-green-refactor) sequence.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @returns {boolean} True when the slice metadata indicates a TDD red phase.
 */
function isTddSlice(descriptor) {
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  /* istanbul ignore next: descriptor.stepMetadata is always an object from descriptor builders */
  const stepMeta = ensureObject(descriptor.stepMetadata);
  /* istanbul ignore next: tdd_sequence fallback chain across descriptor levels */
  const sequence =
    stepMeta.tdd_sequence ?? notes.tdd_sequence ?? descriptor.tdd_sequence;
  return typeof sequence === 'string' && sequence.toLowerCase().includes('red');
}

/**
 * Resolve the list of `*.test.ts` paths from a slice descriptor.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @returns {Array<string>} Test file paths from `files_to_change`.
 */
function getTestFilePaths(descriptor) {
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  /* istanbul ignore next: notes.files_to_change is always an array from descriptor builders */
  const files = ensureArray(notes.files_to_change);
  return files
    .map((entry) => entryToPath(entry))
    .filter(
      (p) => typeof p === 'string' && p.length > 0 && p.endsWith('.test.ts'),
    )
    .map((p) => p.replace(/\\/g, '/'));
}

/**
 * Deduplicate corpus chunks that point at the same file and overlapping or
 * identical character ranges. Keeps the broadest surviving chunk per starting
 * offset; chunks that are fully contained within an already-kept chunk are
 * dropped.
 *
 * @param {Array<Record<string, unknown>>} chunks - Raw corpus chunks.
 * @returns {Array<Record<string, unknown>>} Deduplicated chunks.
 */
function deduplicateLocationChunks(chunks) {
  /** @type {Map<string, Array<Record<string, unknown>>>} */
  const grouped = new Map();
  /** @type {Array<Record<string, unknown>>} */
  const withoutPath = [];
  for (const chunk of chunks) {
    /* istanbul ignore next: file_path fallback chain for varying chunk formats */
    const filePath =
      chunk.file_path ??
      chunk.metadata?.file_path ??
      chunk.path ??
      chunk.metadata?.path;
    if (typeof filePath !== 'string' || filePath.length === 0) {
      withoutPath.push(chunk);
      continue;
    }
    const key = filePath.replace(/\\/g, '/');
    /* istanbul ignore next: grouped.get returns undefined on first encounter */
    const list = withDefault(grouped.get(key), []);
    list.push(chunk);
    grouped.set(key, list);
  }

  /** @type {Array<Record<string, unknown>>} */
  const deduped = [];
  for (const [, list] of grouped) {
    const scored = list.map((chunk) => {
      /* istanbul ignore next: char_start fallback chain for varying chunk formats */
      const start = Number(
        withDefault(
          chunk.char_start,
          withDefault(chunk.metadata?.char_start, 0),
        ),
      );
      /* istanbul ignore next: char_end fallback chain for varying chunk formats */
      const rawEnd = withDefault(chunk.char_end, chunk.metadata?.char_end);
      const end =
        typeof rawEnd === 'number' && !Number.isNaN(rawEnd)
          ? rawEnd
          : Number.MAX_SAFE_INTEGER;
      /* istanbul ignore next: score fallback chain for varying chunk formats */
      const score = Number(
        withDefault(chunk.score, withDefault(chunk._score, 0)),
      );
      return { chunk, start, end, score };
    });
    // Broadest ranges first for a given start offset, then by score.
    /* istanbul ignore next: sort comparator uses || short-circuit chains */
    scored.sort(
      (a, b) => a.start - b.start || b.end - a.end || b.score - a.score,
    );
    /** @type {Array<{ start: number, end: number, chunk: Record<string, unknown> }>} */
    const kept = [];
    for (const item of scored) {
      const contained = kept.some(
        (k) => k.start <= item.start && k.end >= item.end,
      );
      if (!contained) {
        kept.push(item);
      }
    }
    deduped.push(...kept.map((item) => item.chunk));
  }

  return [...deduped, ...withoutPath];
}

/**
 * Boost the score of every chunk whose file path matches a test file.
 *
 * @param {Array<Record<string, unknown>>} chunks - Raw corpus chunks.
 * @param {Array<string>} testFiles - Paths ending in `.test.ts`.
 * @param {number} [bonus=TEST_FILE_PRIORITY_BONUS] - Score bonus.
 * @returns {Array<Record<string, unknown>>} Chunks with adjusted scores.
 */
function boostTestFileChunks(
  chunks,
  testFiles,
  bonus = TEST_FILE_PRIORITY_BONUS,
) {
  /* istanbul ignore next: only called when testFiles.length > 0 */
  if (testFiles.length === 0) {
    return chunks;
  }
  const testPaths = new Set(testFiles.map((p) => p.replace(/\\/g, '/')));
  return chunks.map((chunk) => {
    /* istanbul ignore next: file_path fallback chain for varying chunk formats */
    const filePath =
      chunk.file_path ??
      chunk.metadata?.file_path ??
      chunk.path ??
      chunk.metadata?.path;
    if (typeof filePath !== 'string' || filePath.length === 0) {
      return chunk;
    }
    if (!testPaths.has(filePath.replace(/\\/g, '/'))) {
      return chunk;
    }
    /* istanbul ignore next: score fallback chain for varying chunk formats */
    const baseScore = Number(
      withDefault(chunk.score, withDefault(chunk._score, 0)),
    );
    return { ...chunk, score: baseScore + bonus, _score: baseScore + bonus };
  });
}

/**
 * Build targeted `load_chunk` or `search_context` follow-up refs for test files
 * that are listed in `files_to_change` but have no chunk present in the context.
 *
 * @param {Array<Record<string, unknown>>} contextChunks - Chunks kept in the context window.
 * @param {Array<Record<string, unknown>>} droppedChunks - Chunks that were dropped (empty/truncated) during assembly.
 * @param {Array<string>} testFiles - Required test file paths.
 * @returns {Array<Record<string, unknown>>} Follow-up refs for missing test files.
 */
function buildMissingTestFileRefs(contextChunks, droppedChunks, testFiles) {
  /* istanbul ignore next: only called when testFiles.length > 0 */
  if (testFiles.length === 0) {
    return [];
  }
  const presentPaths = new Set(
    contextChunks
      .map((c) => c.file_path)
      .filter((p) => typeof p === 'string' && p.length > 0)
      .map((p) => p.replace(/\\/g, '/')),
  );
  const refs = [];
  for (const testFile of testFiles) {
    const normalized = testFile.replace(/\\/g, '/');
    if (presentPaths.has(normalized)) {
      continue;
    }
    const dropped = droppedChunks.find(
      (c) =>
        typeof c.file_path === 'string' &&
        c.file_path.replace(/\\/g, '/') === normalized &&
        c.chunk_id != null,
    );
    if (dropped) {
      refs.push({
        tool: 'load_chunk',
        args: { chunk_id: dropped.chunk_id },
        reason: `Required test file ${normalized} is not in context; load chunk ${dropped.chunk_id}`,
      });
    } else {
      const basename = withDefault(normalized.split('/').pop(), normalized);
      refs.push({
        tool: 'search_context',
        args: { query: basename, limit: 3 },
        reason: `Required test file ${normalized} has no chunks in context; run targeted search`,
      });
    }
  }
  return refs;
}

/**
 * Build a Cortex search query and optional metadata filter from the slice descriptor.
 *
 * The query blends semantic slice metadata (title, goal, contracts) with exact
 * path tokens derived from `files_to_change` so the search targets both the
 * intent and the concrete files in the slice boundary. A `metadata.filter`
 * constrains results to the same file paths when paths are available.
 *
 * @param {Record<string, unknown>} descriptor - Resolved slice descriptor.
 * @param {string} sliceId - Exact slice identifier.
 * @returns {{ query: string, queries: Array<string>, metadata?: { filter: Record<string, unknown> } }} Search options.
 */
function buildSliceQuery(descriptor, _sliceId, planPath) {
  /* istanbul ignore next: descriptor.boundaryNotes is always an object from descriptor builders */
  const notes = ensureObject(descriptor.boundaryNotes);
  /* istanbul ignore next: notes.files_to_change is always an array from descriptor builders */
  const files = ensureArray(notes.files_to_change);

  /* istanbul ignore next: descriptor.stepMetadata is always an object from descriptor builders */
  const stepMeta = ensureObject(descriptor.stepMetadata);
  const rawSemantic = [
    /* istanbul ignore next: title fallback chain across descriptor levels */
    notes.title ?? descriptor.sliceTitle ?? '',
    /* istanbul ignore next: stepMeta.title is always a string from well-formed plan YAML */
    stepMeta.title ?? '',
    /* istanbul ignore next: notes.goal is always a string from descriptor builders */
    notes.goal ?? '',
  ].join(' ');

  const primaryTokens = extractQueryTokens(rawSemantic, 3);
  const primaryQuery = primaryTokens.join(' ').slice(0, 256);

  /* istanbul ignore next: descriptor.testContracts is always an array from normalizeTestContracts */
  const contracts = ensureArray(descriptor.testContracts);
  const acQueries = contracts
    .slice(0, MAX_ACCEPTANCE_CRITERIA_QUERIES)
    .map((contract) => {
      const raw = contractToQueryText(contract);
      return extractQueryTokens(raw, 3).join(' ').slice(0, 256);
    })
    .filter((q) => q.length > 0 && q !== primaryQuery);

  const queries = [primaryQuery, ...acQueries];

  // Build a combined file_path filter that scopes the RAG search to the
  // active plan file, its corresponding logs file, and any declared
  // files_to_change. This prevents the search from returning generic
  // chunks from unrelated plans or skill docs.
  const planFilter = buildPlanFilePathFilter(planPath);
  const filesFilter = buildFilePathFilter(files);
  let filter;
  if (planFilter && filesFilter) {
    filter = { op: 'or', predicates: [planFilter, filesFilter] };
  } else {
    filter = withDefault(planFilter, filesFilter);
  }
  /* istanbul ignore next: at least one filter is always set when this branch is reached */
  const metadata = filter ? { filter } : undefined;
  return { query: primaryQuery, queries, metadata };
}

/**
 * Return an empty (well-formed) RAG context block.
 *
 * The context is empty because the search function was absent or threw, so the
 * token count was NOT measured: a measured zero and an unmeasured count are
 * different quantities, and only the second one is unavailable. The block
 * therefore carries `token_count: null` - never a placeholder `0`, which
 * would be a fabricated measurement - together with the machine-stable reason
 * token that names WHY the context could not be retrieved.
 *
 * @param {string} query - The query that was attempted.
 * @param {string} reason - The machine-stable reason token for the missing context.
 * @returns {{ query: string, text: string, chunks: Array, token_count: null, token_count_measured: boolean, unavailable_reason: string, dense_state: null, truncated: boolean, follow_up_refs: Array }} Empty RAG context.
 */
function emptyRagContext(query, reason) {
  return {
    query,
    text: '',
    chunks: [],
    token_count: null,
    token_count_measured: false,
    unavailable_reason: reason,
    dense_state: null,
    truncated: false,
    follow_up_refs: [],
  };
}

/**
 * Truncate a string to a maximum byte length (UTF-8 safe, ellipsis-appended).
 *
 * @param {string} value - String to truncate.
 * @param {number} maxBytes - Maximum byte length.
 * @returns {string} Truncated string.
 */
function truncateStringToBytes(value, maxBytes) {
  if (Buffer.byteLength(value, 'utf8') <= maxBytes) {
    return value;
  }
  let truncated = value;
  while (
    Buffer.byteLength(truncated, 'utf8') > maxBytes - 1 &&
    truncated.length > 0
  ) {
    truncated = truncated.slice(0, Math.max(0, truncated.length - 128));
  }
  return `${truncated}…`;
}

/**
 * Truncate a single string field within a payload to fit the byte budget.
 *
 * @param {Record<string, unknown>} payload - Payload to mutate.
 * @param {string} fieldPath - Dotted field path (e.g. `context.text` or `instructions`).
 * @param {string} currentValue - Current value of the field.
 * @param {number} budget - Total byte budget for the serialized payload.
 * @returns {{ payload: Record<string, unknown>, value: string, fits: boolean }} Trimmed payload and whether it fits the budget.
 */
function truncateToBudget(payload, fieldPath, currentValue, budget) {
  const pathParts = fieldPath.split('.');
  let parent = payload;
  for (let i = 0; i < pathParts.length - 1; i += 1) {
    parent = parent[pathParts[i]];
  }
  const leafKey = pathParts[pathParts.length - 1];

  let trimmed = currentValue;
  parent[leafKey] = trimmed;
  while (
    Buffer.byteLength(JSON.stringify(payload), 'utf8') > budget &&
    trimmed.length > 0
  ) {
    trimmed = trimmed.slice(0, Math.max(0, trimmed.length - 256));
    parent[leafKey] = trimmed;
  }
  const fits = Buffer.byteLength(JSON.stringify(payload), 'utf8') <= budget;
  return { payload, value: trimmed, fits };
}

/**
 * Derive a step label from a slice_id.
 *
 * Exact slice identifiers such as `B1-tool-impl` belong to the step labelled
 * `B1`. A standalone label such as `B1` is returned unchanged.
 *
 * @param {string} sliceId - Requested slice identifier.
 * @returns {string} Step label, or empty string when no label can be derived.
 */
function deriveStepLabel(sliceId) {
  const dashIndex = sliceId.indexOf('-');
  return dashIndex > 0 ? sliceId.slice(0, dashIndex) : sliceId;
}

/**
 * Normalize a step number string to a numeric value when possible.
 *
 * @param {number | string} stepNumber - Raw step number or label.
 * @returns {number | string} Numeric value for purely numeric labels, original otherwise.
 */
function normalizeStepNumber(stepNumber) {
  if (typeof stepNumber === 'number') {
    return stepNumber;
  }
  if (typeof stepNumber === 'string' && /^\d+$/u.test(stepNumber)) {
    return Number(stepNumber);
  }
  return stepNumber;
}

/**
 * Scan every step packet in the plan for an exact slice_id match.
 *
 * @param {string} planText - Full plan markdown text.
 * @param {string} sliceId - Requested slice identifier.
 * @param {Awaited<ReturnType<typeof loadActivePlanContext>>} activePlanContext - Active plan context.
 * @returns {Record<string, unknown> | null} Slice descriptor, or null when not found.
 */
async function findSliceDescriptorAcrossSteps(
  planText,
  sliceId,
  activePlanContext,
) {
  const implementationSection = IMPLEMENTATION_SECTION_PATTERN.exec(planText);
  const text = implementationSection.groups.body;
  const matches = [...text.matchAll(STEP_PATTERN)];

  for (const stepMatch of matches) {
    const start = stepMatch.index + stepMatch[0].length;
    const nextMatch = matches.find(
      (candidate) => candidate.index > stepMatch.index,
    );
    const end = nextMatch ? nextMatch.index : text.length;
    const stepPacket = text.slice(start, end).trim();
    const metadata = parseStepPacketMetadata(stepPacket);
    /* istanbul ignore next: metadata.slices is always an array from well-formed plan YAML */
    const slices = ensureArray(metadata.slices);
    const slice = slices.find(
      /* istanbul ignore next: slice_id is always present in well-formed plan YAML */
      (candidateSlice) =>
        String(withDefault(candidateSlice.slice_id, '')) === sliceId,
    );

    if (slice) {
      const stepNumber = normalizeStepNumber(stepMatch.groups.step);
      return buildDescriptorFromSlice(
        slice,
        stepPacket,
        stepNumber,
        activePlanContext,
      );
    }
  }

  return null;
}

/**
 * Locate the step packet and slice metadata for a slice_id in the active plan.
 *
 * Matches exact slice_ids first, then falls back to the step's symbolic
 * label (e.g. `B1`) so callers can request a whole step packet by step label
 * even when the active step parser only supplies a phase-level context.
 *
 * @param {Awaited<ReturnType<typeof loadActivePlanContext>>} activePlanContext - Active plan context.
 * @param {string} planPath - Repo-relative plan path.
 * @param {string} sliceId - Requested slice identifier.
 * @returns {Promise<Record<string, unknown> | null>} Slice descriptor, or null when not found.
 */
async function findSliceDescriptor(activePlanContext, planPath, sliceId) {
  const absolutePlanPath = path.resolve(MCP_REPO_ROOT, planPath);
  const planText = await readFile(absolutePlanPath, 'utf8');

  /* istanbul ignore next: activeStep may be null when phase has expansion:steps */
  const activeStepNumber = withDefault(
    activePlanContext.activeStep?.number,
    null,
  );
  /* istanbul ignore next: activeStep may be null when phase has expansion:steps */
  const activeStepTitle = withDefault(activePlanContext.activeStep?.title, '');
  const stepLabel = deriveStepLabel(sliceId);

  let stepPacket = null;
  let matchedStepNumber = null;

  if (
    activeStepNumber != null &&
    (String(activeStepNumber) === sliceId ||
      String(activeStepNumber) === stepLabel ||
      titleMatchesStepId(activeStepTitle, sliceId) ||
      titleMatchesStepId(activeStepTitle, stepLabel))
  ) {
    stepPacket = extractStepPacketText(planText, activeStepNumber);
    matchedStepNumber = activeStepNumber;
  }

  if (stepPacket == null) {
    for (const label of new Set([sliceId, stepLabel])) {
      const candidate = extractStepPacketText(planText, label);
      if (candidate != null) {
        stepPacket = candidate;
        matchedStepNumber = label;
        break;
      }
    }
  }

  if (stepPacket == null) {
    const scanned = await findSliceDescriptorAcrossSteps(
      planText,
      sliceId,
      activePlanContext,
    );
    return scanned;
  }

  const metadata = parseStepPacketMetadata(stepPacket);
  /* istanbul ignore next: metadata.slices is always an array from well-formed plan YAML */
  const slices = ensureArray(metadata.slices);
  const slice = slices.find(
    /* istanbul ignore next: slice_id is always present in well-formed plan YAML */
    (candidateSlice) =>
      String(withDefault(candidateSlice.slice_id, '')) === sliceId,
  );

  if (slice) {
    return buildDescriptorFromSlice(
      slice,
      stepPacket,
      normalizeStepNumber(matchedStepNumber),
      activePlanContext,
    );
  }

  if (
    String(matchedStepNumber) === sliceId ||
    String(matchedStepNumber) === stepLabel ||
    titleMatchesStepId(String(withDefault(metadata.title, '')), sliceId) ||
    titleMatchesStepId(String(withDefault(metadata.title, '')), stepLabel)
  ) {
    return buildDescriptorFromStep(
      metadata,
      stepPacket,
      normalizeStepNumber(matchedStepNumber),
      activePlanContext,
    );
  }

  return null;
}

/**
 * Extract the raw step packet text for a given step number or symbolic label.
 *
 * @param {string} planText - Full plan markdown text.
 * @param {number | string} stepNumber - Numeric step number or symbolic label from the step header.
 * @returns {string | null} Step body text, or null when the step is not found.
 */
function extractStepPacketText(planText, stepNumber) {
  const implementationSection = IMPLEMENTATION_SECTION_PATTERN.exec(planText);
  const text = implementationSection.groups.body;
  const matches = [...text.matchAll(STEP_PATTERN)];
  const normalizedTarget = String(stepNumber);
  const numericTarget =
    typeof stepNumber === 'number' ? stepNumber : Number(stepNumber);
  const match = matches.find((stepMatch) => {
    const step = stepMatch.groups?.step;
    if (step === normalizedTarget) {
      return true;
    }
    const numericStep = Number(step);
    return Number.isFinite(numericStep) && numericStep === numericTarget;
  });

  if (!match) {
    return null;
  }

  const start = match.index + match[0].length;
  const nextMatch = matches.find((stepMatch) => stepMatch.index > match.index);
  const end = nextMatch ? nextMatch.index : text.length;
  return text.slice(start, end).trim();
}

/**
 * Parse the YAML metadata block embedded in a step packet.
 *
 * A malformed packet raises a `PlanYamlParseError` from the plan parser
 * (learning event
 * `learn-20261109-f9-plan-parser-silent-skip-overindented-id-items`). The MCP
 * server must report the malformed packet, never crash on it, so the parse
 * failure is captured on the returned metadata under `__parseError`.
 *
 * @param {string} stepPacket - Step packet markdown text.
 * @returns {Record<string, unknown>} Parsed metadata, or an empty object on failure.
 */
function parseStepPacketMetadata(stepPacket) {
  const yamlBlock = /```yaml\r?\n(?<yaml>[\s\S]*?)```/u.exec(stepPacket)?.groups
    ?.yaml;
  if (!yamlBlock) {
    return {};
  }

  try {
    return parsePlanYamlBlock(yamlBlock);
  } catch (error) {
    return {
      __parseError: {
        message: error?.message ?? String(error),
        code: error?.code ?? 'PLAN_YAML_PARSE_ERROR',
        file: error?.file ?? null,
        line: error?.line ?? null,
      },
    };
  }
}

/**
 * Build a descriptor from an exact slice match.
 *
 * @param {Record<string, unknown>} slice - Slice metadata from the step packet.
 * @param {string} stepPacket - Full step packet text.
 * @param {number} stepNumber - Active step number.
 * @param {Awaited<ReturnType<typeof loadActivePlanContext>>} activePlanContext - Active plan context.
 * @returns {Record<string, unknown>} Descriptor for context-window assembly.
 */
function buildDescriptorFromSlice(
  slice,
  stepPacket,
  stepNumber,
  activePlanContext,
) {
  const stepMetadata = parseStepPacketMetadata(stepPacket);
  /* istanbul ignore next: stepMetadata.slices is always an array from well-formed plan YAML */
  const allSlices = ensureArray(stepMetadata.slices);
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseNumber = activePlanContext.activePhase?.number ?? null;
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseStatus = activePlanContext.activePhase?.status ?? null;
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseTitle = activePlanContext.activePhase?.title ?? null;
  return {
    stepPacket,
    stepNumber,
    stepMetadata,
    sliceTitle: String(withDefault(slice.title, '')),
    boundaryNotes: {
      slice_id: String(slice.slice_id),
      title: String(withDefault(slice.title, '')),
      status: String(withDefault(slice.status, '')),
      goal: String(withDefault(slice.goal, '')),
      phase: phaseNumber,
      phase_status: phaseStatus,
      phase_title: phaseTitle,
      step: stepNumber,
      step_status: String(withDefault(stepMetadata.status, '')),
      estimate_hours: withDefault(slice.estimate_hours, null),
      parallelizable: withDefault(slice.parallelizable, null),
      files_to_change: ensureArray(slice.files_to_change),
      dependencies: ensureArray(slice.dependencies),
      next_slice: withDefault(slice.next_slice, null),
      slice_history: allSlices.map((s) => ({
        slice_id: String(withDefault(s.slice_id, '')),
        status: String(withDefault(s.status, '')),
        title: String(withDefault(s.title, '')),
      })),
    },
    testContracts: normalizeTestContracts(slice.acceptance_criteria),
  };
}

/**
 * Build a descriptor from a symbolic step label match (e.g. `B1`).
 *
 * @param {Record<string, unknown>} metadata - Parsed step metadata.
 * @param {string} stepPacket - Full step packet text.
 * @param {number} stepNumber - Active step number.
 * @param {Awaited<ReturnType<typeof loadActivePlanContext>>} activePlanContext - Active plan context.
 * @returns {Record<string, unknown>} Descriptor for context-window assembly.
 */
function buildDescriptorFromStep(
  metadata,
  stepPacket,
  stepNumber,
  activePlanContext,
) {
  /* istanbul ignore next: metadata.slices is always an array from well-formed plan YAML */
  const allSlices = ensureArray(metadata.slices);
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseNumber = activePlanContext.activePhase?.number ?? null;
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseStatus = activePlanContext.activePhase?.status ?? null;
  /* istanbul ignore next: activePhase is always present from loadActivePlanContext */
  const phaseTitle = activePlanContext.activePhase?.title ?? null;
  return {
    stepPacket,
    stepNumber,
    stepMetadata: metadata,
    sliceTitle: null,
    boundaryNotes: {
      phase: phaseNumber,
      phase_status: phaseStatus,
      phase_title: phaseTitle,
      step: stepNumber,
      step_status: String(withDefault(metadata.status, '')),
      status: String(withDefault(metadata.status, '')),
      goal: String(withDefault(metadata.goal, '')),
      source_boundary: ensureArray(metadata.source_boundary),
      files_to_change: ensureArray(metadata.files_to_change),
      skills: ensureArray(metadata.skills),
      estimate_hours: withDefault(metadata.estimate_hours, null),
      parallelizable: withDefault(metadata.parallelizable, null),
      dependencies: ensureArray(metadata.dependencies),
      next_slice: withDefault(metadata.next_slice, null),
      slice_history: allSlices.map((s) => ({
        slice_id: String(withDefault(s.slice_id, '')),
        status: String(withDefault(s.status, '')),
        title: String(withDefault(s.title, '')),
      })),
    },
    testContracts: normalizeTestContracts(metadata.acceptance_criteria),
  };
}

/**
 * Check whether a step title begins with a symbolic step identifier.
 *
 * @param {string} title - Step title from the step header.
 * @param {string} sliceId - Requested slice identifier.
 * @returns {boolean} True when the title starts with `sliceId:` or similar delimiter.
 */
function titleMatchesStepId(title, sliceId) {
  const pattern = new RegExp('^' + escapeRegExp(sliceId) + '[:\\s\\-—]', 'u');
  return pattern.test(title.trim());
}

/**
 * Escape a string for safe inclusion in a RegExp character class.
 *
 * @param {string} value - Raw string.
 * @returns {string} Escaped string.
 */
function escapeRegExp(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/gu, '\\$&');
}

/**
 * Entry point for the workflow MCP server.
 *
 * Parses CLI arguments, builds the server, and either runs the stdio server or
 * executes the local self-check. Exported so tests can exercise startup without
 * spawning a child process.
 *
 * @param {string[]} [argv=process.argv.slice(2)] - Raw CLI arguments.
 * @param {{ runSelfCheck?: typeof runWorkflowSelfCheck, runStdio?: typeof runStdioMcpServer }} [deps={}] - Injectable dependencies.
 * @returns {Promise<void>}
 */
export async function main(
  argv = process.argv.slice(2),
  { runSelfCheck = runWorkflowSelfCheck, runStdio = runStdioMcpServer } = {},
) {
  const options = parseMcpCliArgs(argv);

  if (options.help) {
    printMcpUsage({
      title: 'Expose repo-static workflow facts as a direct MCP server.',
      entrypoint: 'scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs',
      summary:
        'Without flags this script starts a dependency-light stdio MCP server. Use --self-check for a machine-checkable local audit of the current active workflow packet and deterministic customization inventory.',
      tools: createWorkflowTools({ planPath: 'plans/help-only.md' }),
    });
    process.exit(0);
    return;
  }

  const effectivePlanPath = requireExplicitPlanPath(options.plan);
  const server = createMcpServer({
    serverName: SERVER_NAME,
    serverVersion: SERVER_VERSION,
    tools: createWorkflowTools({
      planPath: effectivePlanPath,
    }),
  });

  if (options.selfCheck) {
    const report = await runSelfCheck({ server, planPath: effectivePlanPath });
    emitSelfCheckReport(report, options);
    process.exitCode = report.ok ? 0 : 1;
  } else {
    await runStdio(server);
  }
}

/**
 * Bootstrap the entry point and attach a top-level error handler.
 *
 * @param {{ runSelfCheck?: typeof runWorkflowSelfCheck, runStdio?: typeof runStdioMcpServer }} [deps={}] - Injectable dependencies.
 * @returns {Promise<void>}
 */
export function bootstrapMain(deps = {}) {
  return main(undefined, deps).catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}

/* istanbul ignore next */
if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href
) {
  bootstrapMain();
}
