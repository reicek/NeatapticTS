#!/usr/bin/env node
/**
 * @module slice-ledger.gate
 * @description The fail-closed DONE-CLOSURE GATE of the vertical slice B
 * (AC-V2-E). It scans a tracker for the slices that carry `[DONE]` and
 * demands, for every one of them that is IN SCOPE, exactly ONE valid ledger
 * block in the companion log.
 *
 * WHAT MAKES THE GATE FAIL-CLOSED: a DONE slice with no ledger, with a
 * malformed ledger, with a duplicated ledger, with a ledger of an unknown
 * schema version, with a ledger that carries a forbidden field, with an
 * available counter that claims no source, no measures string or no scope,
 * with an unavailable counter that was written as a zero, or with a
 * `measurement_state: CORRUPT` is a HARD FAILURE and the DONE transition is
 * refused.
 *
 * WHAT IS NEVER AN EXEMPTION: the layer-A reporting states (`ENABLED`,
 * `DISABLED`, `STALE`, `NO-DATA`) are NOT exemptions. The OpenTelemetry
 * layer is optional and fail-open; the repo-owned measurement is not. Only
 * the layer-B `CORRUPT` state blocks the transition, and a RECOVERED ledger
 * (`UNAVAILABLE`, a null duration and null counters) is HONEST and accepted.
 *
 * THE FORWARD-ONLY RULE (R-7): the gate binds only FROM the activation
 * marker, so a slice that closed BEFORE the writer and the gate landed is
 * never refused and is never back-filled. The marker is the tracker's own
 * `ledger_activation_marker` when it declares one and the built-in marker of
 * the slice that lands the gate otherwise; a slice that is ordered BEFORE
 * the marker is out of scope. The measured pre-existing set can also be
 * given on the command line.
 *
 * THE VACUOUS PATH IS REMOVED (R3): a tracker that carries no DONE slice in
 * scope makes the gate check NOTHING, and a gate that checked NOTHING is
 * never green. Such a scope FAILS with the named reason
 * `no-done-slice-in-scope`. There is no VACUOUS verdict and no vacuity
 * escape hatch any more.
 *
 * THE SIX-FIELD SUMMARY CONTRACT (R7): a tracker whose `.logs.md` companion
 * declares a `## Slice summaries` section carries ONE `slice_summary:` block
 * per DONE slice that is in scope. The block carries the six CONTENT fields
 * `outcome`, `decisions`, `duration_ms`, `context_tokens`, `tool_executions`
 * and `evidence`, plus the `slice_id` ATTRIBUTION key that makes the summary
 * attributable to its slice. The contract is OPT-IN: a companion log that
 * declares no `## Slice summaries` section is unaffected, and the declaration
 * MUST be a REAL heading OUTSIDE every fenced code block - a heading that
 * lies INSIDE a fenced example of ANY language NEVER adopts the contract.
 * The gate emits
 * exactly five machine-stable reasons for it: `missing-summary`,
 * `duplicate-summary`, `malformed-summary`, `unknown-summary-slice` and
 * `incomplete-summary-field`.
 *
 * THE MEASURED COUNTER IS A NUMBER, AND 0 IS A NUMBER: `duration_ms`,
 * `context_tokens` and `tool_executions` are MEASURED NON-NEGATIVE whole
 * numbers, and a MEASURED 0 is ACCEPTED, because a truthful zero is a
 * measurement and not a fabricated one. `null` is the ONLY expression of an
 * UNAVAILABLE counter, a NEGATIVE or FRACTIONAL value is refused, and every
 * null counter MUST be named EXPLICITLY by a `decisions` entry that states
 * why it is unavailable. `decisions` is a NON-EMPTY list of non-empty
 * strings.
 *
 * THE GATE NEVER REWRITES ANYTHING: not the tracker, not the companion log.
 * It reads and it reports.
 *
 * THE COMMAND LINE:
 *
 *   node scripts/agent-customization/gates/slice-ledger.gate.mjs \
 *     --json --plan=<planPath> \
 *     [--logs=<logsPath>] [--pre-existing-done=<csv slice ids>]
 *
 * @example
 * node scripts/agent-customization/gates/slice-ledger.gate.mjs --json \
 *   --plan plans/completed/opentelemetry-slice-telemetry.plans.md
 * // => { "pass": true, ... }
 */
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { validateLedgerBlock } from '../../telemetry/telemetry-contract.mjs';
import {
  extractFencedBlocks,
  extractLedgerBlocks,
  isDone,
  parseYamlSubset,
  readTrackerSlices,
} from '../../telemetry/ledger-state.mjs';
import { companionLogPath, planStem } from '../../telemetry/write-slice-ledger.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');

/** The repo-relative path of the writer the refusal names. */
const WRITER_RELPATH = 'scripts/telemetry/write-slice-ledger.mjs';
/** The built-in activation marker: the slice that lands the writer and the gate. */
const BUILT_IN_ACTIVATION_MARKER = 'OT-V2-2';
/** The key a tracker declares its own activation marker under. */
const ACTIVATION_MARKER_KEY = 'ledger_activation_marker';
/** The machine-stable reason a scope that checks NOTHING is refused with. */
const VACUITY_REASON = 'no-done-slice-in-scope';
/** The root key of a slice-summary block. */
const SUMMARY_ROOT_KEY = 'slice_summary';
/**
 * The heading a companion log declares to ADOPT the summary contract.
 *
 * The declaration IS the opt-in trigger: a companion log that carries no
 * `## Slice summaries` section is unaffected by the contract.
 */
const SUMMARY_SECTION_PATTERN = /^#{1,6}[ \t]+Slice summaries[ \t]*$/m;
/** The six CONTENT fields a summary block must carry. */
const SUMMARY_FIELDS = Object.freeze([
  'outcome',
  'decisions',
  'duration_ms',
  'context_tokens',
  'tool_executions',
  'evidence',
]);
/** The legal outcomes of a summary. */
const SUMMARY_OUTCOMES = Object.freeze(['pass', 'fail', 'partial', 'skipped']);
/** The counter name the contract demands. */
const SUMMARY_COUNTER_KEY = 'tool_executions';
/** The counter name the contract refuses: the ledger vocabulary is the law. */
const REFUSED_COUNTER_KEY = 'tool_calls';
/** The three numeric COUNTER fields of a summary. */
const SUMMARY_COUNTER_FIELDS = Object.freeze(['duration_ms', 'context_tokens', SUMMARY_COUNTER_KEY]);
/**
 * The names a decision entry may use to name ONE counter EXPLICITLY.
 *
 * The first alias of every counter is the field name itself; the second is
 * the SINGULAR stem, so a decision that writes `context-token` names the
 * `context_tokens` counter.
 */
const COUNTER_NAME_ALIASES = Object.freeze({
  duration_ms: ['duration_ms', 'duration'],
  context_tokens: ['context_tokens', 'context_token'],
  tool_executions: ['tool_executions', 'tool_execution'],
});
/**
 * The markers a decision entry must carry to STATE WHY a counter is null.
 *
 * The vocabulary is published in `.github/skills/tracker-handoff/SKILL.md`, so
 * the gate and the published contract agree on what "states why" means. Every
 * marker is written in the NORMALIZED form of `normalizeForName`.
 */
const UNAVAILABILITY_MARKERS = Object.freeze([
  'unavailable',
  'not_available',
  'not_measurable',
  'not_measured',
  'not_reported',
  'unknown',
  'no_data',
]);
/** The five machine-stable reasons of the summary contract. */
const SUMMARY_REASONS = Object.freeze([
  'missing-summary',
  'duplicate-summary',
  'malformed-summary',
  'unknown-summary-slice',
  'incomplete-summary-field',
]);
/** The summary-contract posture of a companion log. */
const SUMMARY_CONTRACT_ENFORCED = 'enforced';
/** The summary-contract posture of a companion log that declares no section. */
const SUMMARY_CONTRACT_NOT_DECLARED = 'not-declared';

/**
 * Tells whether a value is a non-empty string.
 *
 * @param {unknown} value The value to test.
 * @returns {boolean} True for a non-empty string.
 * @example
 * isNonEmptyString('scope');
 * // => true
 */
function isNonEmptyString(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

/**
 * Parses the command line of the gate.
 *
 * Both spellings of every flag are accepted: `--flag value` and
 * `--flag=value`.
 *
 * @param {string[]} argv The arguments after the script path.
 * @returns {{ plan: string|null, logs: string|null, preExistingDone: string[], json: boolean }} The parsed options.
 * @example
 * parseArgs(['--json', '--plan', 'plans/x.plans.md']);
 * // => { plan: 'plans/x.plans.md', logs: null, preExistingDone: [], json: true }
 */
export function parseArgs(argv) {
  const options = { plan: null, logs: null, preExistingDone: [], json: false };
  const valueFlags = new Map([
    ['--plan', 'plan'],
    ['--logs', 'logs'],
    ['--pre-existing-done', 'preExistingDone'],
  ]);
  for (let index = 0; index < argv.length; index += 1) {
    const argument = String(argv[index]);
    if (argument === '--json') {
      options.json = true;
      continue;
    }
    const separator = argument.indexOf('=');
    if (separator > 0) {
      const name = argument.slice(0, separator);
      const key = valueFlags.get(name);
      if (key === undefined) continue;
      const value = argument.slice(separator + 1);
      options[key] = key === 'preExistingDone' ? splitSliceIds(value) : value;
      continue;
    }
    const key = valueFlags.get(argument);
    if (key === undefined) continue;
    const value = argv[index + 1];
    if (value === undefined) continue;
    options[key] = key === 'preExistingDone' ? splitSliceIds(value) : value;
    index += 1;
  }
  return options;
}

/**
 * Splits a comma-separated list of slice ids.
 *
 * @param {string} value The raw list.
 * @returns {string[]} The slice ids.
 * @example
 * splitSliceIds('OT-V1-1, OT-V1-2');
 * // => ['OT-V1-1', 'OT-V1-2']
 */
export function splitSliceIds(value) {
  return String(value ?? '')
    .split(',')
    .map((entry) => entry.trim())
    .filter((entry) => entry.length > 0);
}

/**
 * Measures the pre-existing DONE set of a tracker.
 *
 * The set is the union of the MEASURED set given on the command line and
 * the slices that the tracker orders BEFORE the activation marker. A tracker
 * that declares no marker and a marker that the tracker does not carry
 * leave the set to the command line alone - the gate never guesses a
 * boundary it cannot measure.
 *
 * @param {{ slices: Array<{ slice_id: string, status: string, index: number }>, activation_marker: string|null }} tracker The tracker.
 * @param {string[]} measured The measured pre-existing slice ids.
 * @returns {{ preExisting: string[], marker: string|null, markerIndex: number }} The measured set.
 * @example
 * measurePreExisting({ slices: [{ slice_id: 'OT-V2-2', status: '[DONE]', index: 0 }], activation_marker: null }, []);
 * // => { preExisting: [], marker: 'OT-V2-2', markerIndex: -1 }
 */
export function measurePreExisting(tracker, measured) {
  const marker = isNonEmptyString(tracker.activation_marker)
    ? tracker.activation_marker.trim()
    : BUILT_IN_ACTIVATION_MARKER;
  const markerIndex = tracker.slices.findIndex((entry) => entry.slice_id === marker);
  const preExisting = new Set(measured);
  if (markerIndex > 0) {
    for (const entry of tracker.slices.slice(0, markerIndex)) preExisting.add(entry.slice_id);
  }
  return { preExisting: [...preExisting], marker, markerIndex };
}

/**
 * Checks the layer-B rules the shared validator does not cover.
 *
 * The shared validator of the contract module checks the required keys, the
 * schema version, the forbidden keys, the two state enums and the
 * availability of every counter. It does NOT check the `scope` of an
 * available counter, and it accepts `measurement_state: CORRUPT` as a legal
 * enum - the two rules the gate adds.
 *
 * @param {Record<string, unknown>} block The ledger block.
 * @returns {string[]} The reasons the block is refused, or an empty list.
 * @example
 * checkGateOnlyRules(block);
 * // => []
 */
export function checkGateOnlyRules(block) {
  const reasons = [];
  const usage = block.usage !== null && typeof block.usage === 'object' ? block.usage : {};
  const toolExecutions =
    usage.tool_executions !== null && typeof usage.tool_executions === 'object'
      ? usage.tool_executions
      : null;
  if (toolExecutions !== null && toolExecutions.available === true) {
    if (!isNonEmptyString(toolExecutions.scope)) {
      reasons.push('an available `usage.tool_executions` counter carries no `scope`');
    }
  }
  if (block.measurement_state === 'CORRUPT') {
    reasons.push('the ledger block records a corrupt measurement');
  }
  return reasons;
}

/**
 * Checks one DONE slice against the ledger blocks of the companion log.
 *
 * @param {{ sliceId: string, planId: string, blocks: Array<{ block: Record<string, unknown>|null, error: string|null }> }} request The request.
 * @returns {{ failures: Array<{ slice_id: string, kind: string, detail: string }> }} The failures.
 * @example
 * checkSlice({ sliceId: 'OT-V2-2', planId: 'p', blocks: [] });
 * // => { failures: [{ slice_id: 'OT-V2-2', kind: 'missing-ledger', detail: '...' }] }
 */
export function checkSlice(request) {
  const { sliceId, planId, blocks } = request;
  const failures = [];
  const mine = blocks.filter(
    (entry) =>
      entry.block !== null &&
      entry.block.slice_id === sliceId &&
      (entry.block.plan_id === undefined || entry.block.plan_id === planId),
  );
  if (mine.length === 0) {
    failures.push({
      slice_id: sliceId,
      kind: 'missing-ledger',
      detail: `no ledger block for ${planId}/${sliceId} is in the companion log`,
    });
    return { failures };
  }
  if (mine.length > 1) {
    failures.push({
      slice_id: sliceId,
      kind: 'duplicate-ledger',
      detail: `the companion log carries ${mine.length} ledger blocks for ${planId}/${sliceId}; exactly one is demanded`,
    });
    return { failures };
  }
  const block = mine[0].block;
  const verdict = validateLedgerBlock(block);
  if (!verdict.valid) {
    failures.push({
      slice_id: sliceId,
      kind: 'invalid-ledger',
      detail: verdict.errors.join('; '),
    });
    return { failures };
  }
  const reasons = checkGateOnlyRules(block);
  if (reasons.length > 0) {
    failures.push({
      slice_id: sliceId,
      kind: 'invalid-ledger',
      detail: reasons.join('; '),
    });
  }
  return { failures };
}

/**
 * Tells whether a value is a plain mapping.
 *
 * @param {unknown} value The value to test.
 * @returns {boolean} True for a non-null, non-array object.
 * @example
 * isPlainObject({ outcome: 'pass' });
 * // => true
 */
function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

/**
 * Removes every fenced code block from a text, whatever its language.
 *
 * The shared `extractFencedBlocks` of `scripts/telemetry/ledger-state.mjs`
 * returns `yaml` blocks ONLY, so the gate scans the fences ITSELF: a heading
 * that lies INSIDE a fenced example - of ANY language - is NOT a
 * declaration. An UNCLOSED fence swallows the rest of the text, which is
 * the conservative reading.
 *
 * @param {string} text The text.
 * @returns {string} The text with every fenced region removed.
 * @example
 * stripFencedCodeBlocks('```md\n## Slice summaries\n```\n');
 * // => '\n'
 */
function stripFencedCodeBlocks(text) {
  const lines = String(text ?? '').split(/\r?\n/);
  const kept = [];
  let openFence = null;
  for (const line of lines) {
    if (openFence === null) {
      const opening = /^[ \t]{0,3}(`{3,}|~{3,})(.*)$/.exec(line);
      if (opening === null) {
        kept.push(line);
        continue;
      }
      openFence = { marker: opening[1][0], length: opening[1].length };
      continue;
    }
    const closing = /^[ \t]{0,3}(`{3,}|~{3,})[ \t]*$/.exec(line);
    if (
      closing !== null &&
      closing[1][0] === openFence.marker &&
      closing[1].length >= openFence.length
    ) {
      openFence = null;
    }
  }
  return kept.join('\n');
}

/**
 * Tells whether a companion log DECLARES the summary contract.
 *
 * The declaration is the opt-in trigger: a companion log that carries no
 * `## Slice summaries` section is unaffected by the six-field contract. The
 * heading must be a REAL heading OUTSIDE every fenced code block, so a
 * heading that lives inside a fenced example - of ANY language - NEVER
 * adopts the contract.
 *
 * @param {string} logText The companion log text.
 * @returns {boolean} True when the log declares the section.
 * @example
 * declaresSliceSummaries('## Slice summaries\n');
 * // => true
 * @example
 * declaresSliceSummaries('```md\n## Slice summaries\n```\n');
 * // => false
 */
export function declaresSliceSummaries(logText) {
  return SUMMARY_SECTION_PATTERN.test(stripFencedCodeBlocks(String(logText ?? '')));
}

/**
 * Extracts every SUMMARY block of a companion log and parses it.
 *
 * A block is a summary block when its first line is the summary root key. A
 * summary block that does not parse, or that carries no mapping, is REPORTED
 * with its error instead of being dropped, because an unreadable summary is a
 * HARD FAILURE and never an invisible artefact. The shared parser of
 * `scripts/telemetry/ledger-state.mjs` is REUSED: the gate never
 * re-implements the YAML subset.
 *
 * @param {string} logText The companion log text.
 * @returns {Array<{ body: string, block: Record<string, unknown>|null, error: string|null }>} The summary blocks.
 * @example
 * extractSummaryBlocks('```yaml\nslice_summary:\n  slice_id: x\n```');
 * // => [{ body: '...', block: { slice_id: 'x' }, error: null }]
 */
export function extractSummaryBlocks(logText) {
  const blocks = [];
  for (const body of extractFencedBlocks(logText)) {
    const firstLine = body.split(/\r?\n/).find((line) => line.trim().length > 0);
    if (firstLine === undefined || firstLine.trim() !== `${SUMMARY_ROOT_KEY}:`) continue;
    try {
      const parsed = parseYamlSubset(body);
      const block = parsed[SUMMARY_ROOT_KEY];
      if (!isPlainObject(block)) {
        blocks.push({
          body,
          block: null,
          error: `the \`${SUMMARY_ROOT_KEY}\` block carries no mapping`,
        });
        continue;
      }
      blocks.push({ body, block, error: null });
    } catch (error) {
      blocks.push({
        body,
        block: null,
        error: error instanceof Error ? error.message : String(error),
      });
    }
  }
  return blocks;
}

/**
 * Normalizes a decision entry so a counter name is matched on ONE form.
 *
 * The entry is lowercased and every run of characters that is neither a
 * letter nor a digit becomes an underscore, so `context-token`,
 * `context token` and `context_tokens` all reduce to the same text.
 *
 * @param {string} entry The decision entry.
 * @returns {string} The normalized text.
 * @example
 * normalizeForName('The context-token count');
 * // => 'the_context_token_count'
 */
function normalizeForName(entry) {
  return String(entry ?? '')
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

/**
 * Tells whether a decision entry names ONE counter EXPLICITLY.
 *
 * @param {string} entry The decision entry.
 * @param {string} field The counter field name.
 * @returns {boolean} True when the entry names the counter.
 * @example
 * namesCounter('the context-token count is unavailable', 'context_tokens');
 * // => true
 */
function namesCounter(entry, field) {
  const normalized = normalizeForName(entry);
  const aliases = COUNTER_NAME_ALIASES[field] ?? [field];
  return aliases.some((alias) => normalized.includes(alias));
}

/**
 * Tells whether a decision entry STATES WHY a counter is unavailable.
 *
 * @param {string} entry The decision entry.
 * @returns {boolean} True when the entry carries an unavailability marker.
 * @example
 * statesUnavailability('the count is UNAVAILABLE');
 * // => true
 */
function statesUnavailability(entry) {
  const normalized = normalizeForName(entry);
  return UNAVAILABILITY_MARKERS.some((marker) => normalized.includes(marker));
}

/**
 * Checks the six CONTENT fields of one summary.
 *
 * The rules are the published ones: `outcome` is an enum and never free
 * text, `decisions` is a NON-EMPTY list of non-empty strings, the three
 * numeric fields are MEASURED NON-NEGATIVE whole numbers - a MEASURED 0 is
 * ACCEPTED, because a truthful zero is a measurement and not a fabricated
 * one - or NULL, and every NULL counter must be named EXPLICITLY by a
 * decision that states why it is unavailable, `evidence` names at least one
 * durable pointer, and the counter is named `tool_executions` and NEVER
 * `tool_calls`.
 *
 * @param {Record<string, unknown>} summary The parsed summary.
 * @returns {string[]} The reasons the summary is refused, or an empty list.
 * @example
 * checkSummaryFields({ outcome: 'pass', decisions: ['the decision'], duration_ms: 1, context_tokens: 0, tool_executions: 2, evidence: ['a'] });
 * // => []
 */
export function checkSummaryFields(summary) {
  const reasons = [];
  if (!isPlainObject(summary)) return ['the summary carries no mapping'];
  if (Object.prototype.hasOwnProperty.call(summary, REFUSED_COUNTER_KEY)) {
    reasons.push(
      `the counter \`${REFUSED_COUNTER_KEY}\` is refused; the counter is named \`${SUMMARY_COUNTER_KEY}\``,
    );
  }
  if (!Object.prototype.hasOwnProperty.call(summary, 'outcome')) {
    reasons.push('the summary carries no `outcome` field');
  } else if (
    !isNonEmptyString(summary.outcome) ||
    !SUMMARY_OUTCOMES.includes(String(summary.outcome).trim())
  ) {
    reasons.push(`the field \`outcome\` must be one of ${SUMMARY_OUTCOMES.join(' | ')}`);
  }
  const decisionEntries = [];
  if (!Object.prototype.hasOwnProperty.call(summary, 'decisions')) {
    reasons.push('the summary carries no `decisions` field');
  } else {
    const decisions = summary.decisions;
    if (!Array.isArray(decisions) || decisions.length === 0) {
      reasons.push(
        'the field `decisions` must be a NON-EMPTY list of the decisions the slice took',
      );
    } else if (decisions.some((entry) => !isNonEmptyString(entry))) {
      reasons.push('every entry of the field `decisions` must be a non-empty string');
    } else {
      for (const entry of decisions) decisionEntries.push(entry);
    }
  }
  if (!Object.prototype.hasOwnProperty.call(summary, 'evidence')) {
    reasons.push('the summary carries no `evidence` field');
  } else {
    const evidence = summary.evidence;
    if (isNonEmptyString(evidence)) {
      // one pointer is enough
    } else if (Array.isArray(evidence)) {
      if (evidence.length === 0) {
        reasons.push('the field `evidence` must name at least one durable pointer');
      } else if (evidence.some((entry) => !isNonEmptyString(entry))) {
        reasons.push('every entry of the field `evidence` must be a non-empty string');
      }
    } else {
      reasons.push('the field `evidence` must be a non-empty pointer to durable evidence');
    }
  }
  const nullCounters = [];
  for (const field of SUMMARY_COUNTER_FIELDS) {
    if (!Object.prototype.hasOwnProperty.call(summary, field)) {
      reasons.push(`the summary carries no \`${field}\` field`);
      continue;
    }
    const value = summary[field];
    if (value === null) {
      nullCounters.push(field);
      continue;
    }
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      reasons.push(
        `the field \`${field}\` must be a MEASURED NON-NEGATIVE whole number (0 INCLUDED) or null`,
      );
    }
  }
  for (const field of nullCounters) {
    const named = decisionEntries.some(
      (entry) => namesCounter(entry, field) && statesUnavailability(entry),
    );
    if (!named) {
      reasons.push(
        `the field \`${field}\` is null and no decision names it and states why the counter is unavailable`,
      );
    }
  }
  return reasons;
}

/**
 * Checks the summary blocks of a companion log against the tracker.
 *
 * The in-scope DONE slices are DEMANDED one summary each. A block that names
 * a slice the tracker does not carry is refused, a duplicated block is
 * refused and a block that cannot be read is refused. A summary of a slice
 * that closed BEFORE the activation marker is neither demanded nor refused:
 * the forward-only rule never back-fills.
 *
 * @param {{ requiredSliceIds: string[], trackerSliceIds: string[], summaryBlocks: Array<{ body: string, block: Record<string, unknown>|null, error: string|null }> }} request The request.
 * @returns {{ failures: Array<{ slice_id: string|null, kind: string, detail: string }>, checked: number }} The failures and the number of validated summaries.
 * @example
 * checkSummaries({ requiredSliceIds: ['OT-V2-2'], trackerSliceIds: ['OT-V2-2'], summaryBlocks: [] });
 * // => { failures: [{ slice_id: 'OT-V2-2', kind: 'missing-summary', detail: '...' }], checked: 0 }
 */
export function checkSummaries(request) {
  const { requiredSliceIds, trackerSliceIds, summaryBlocks } = request;
  const failures = [];
  const trackerSet = new Set(trackerSliceIds);
  const bySlice = new Map();
  for (const entry of summaryBlocks) {
    if (entry.block === null) {
      failures.push({
        slice_id: null,
        kind: 'malformed-summary',
        detail: `a ${SUMMARY_ROOT_KEY} block of the companion log carries no parsable summary: ${entry.error ?? 'the block does not parse'}`,
      });
      continue;
    }
    const sliceId = isNonEmptyString(entry.block.slice_id)
      ? String(entry.block.slice_id).trim()
      : '';
    if (sliceId.length === 0) {
      failures.push({
        slice_id: null,
        kind: 'malformed-summary',
        detail: `a ${SUMMARY_ROOT_KEY} block of the companion log declares no slice id and is attributed to no slice`,
      });
      continue;
    }
    if (!trackerSet.has(sliceId)) {
      failures.push({
        slice_id: sliceId,
        kind: 'unknown-summary-slice',
        detail: `the summary names the slice ${sliceId}, which the tracker does not carry`,
      });
      continue;
    }
    const entries = bySlice.get(sliceId) ?? [];
    entries.push(entry);
    bySlice.set(sliceId, entries);
  }
  for (const [sliceId, entries] of bySlice) {
    if (entries.length > 1) {
      failures.push({
        slice_id: sliceId,
        kind: 'duplicate-summary',
        detail: `the companion log carries ${entries.length} ${SUMMARY_ROOT_KEY} blocks for ${sliceId}; exactly one is demanded`,
      });
    }
  }
  let checked = 0;
  for (const sliceId of requiredSliceIds) {
    const entries = bySlice.get(sliceId) ?? [];
    if (entries.length === 0) {
      failures.push({
        slice_id: sliceId,
        kind: 'missing-summary',
        detail: `no ${SUMMARY_ROOT_KEY} block for ${sliceId} is in the companion log`,
      });
      continue;
    }
    if (entries.length > 1) continue;
    const reasons = checkSummaryFields(entries[0].block);
    if (reasons.length > 0) {
      failures.push({
        slice_id: sliceId,
        kind: 'incomplete-summary-field',
        detail: reasons.join('; '),
      });
      continue;
    }
    checked += 1;
  }
  return { failures, checked };
}

/**
 * Builds the actionable refusal of one failure.
 *
 * The ledger refusal names the writer command and the disabled-layer rule;
 * the summary refusal names the section and the six-field rule; the vacuity
 * refusal names the reason a gate that checked nothing is never green.
 *
 * @param {{ slice_id: string|null, kind: string, detail: string }} failure The failure.
 * @param {{ logPath: string, planPath: string, planId: string }} context The paths of the run.
 * @returns {string} The refusal message.
 * @example
 * refusalMessage({ slice_id: 'OT-V2-2', kind: 'missing-summary', detail: 'x' }, context);
 * // => 'refusing the DONE transition of OT-V2-2: missing-summary - x\n...'
 */
function refusalMessage(failure, context) {
  const { logPath, planPath, planId } = context;
  const slice = failure.slice_id ?? 'an unattributable block';
  const head = `refusing the DONE transition of ${slice}: ${failure.kind} - ${failure.detail}\n`;
  if (failure.kind === VACUITY_REASON) {
    return (
      head +
      `the tracker ${path.basename(planPath)} carries no DONE slice in scope of the ledger contract.\n` +
      'the rule: a gate that checked NOTHING is never green; the tracker must carry at least one DONE slice in scope, or the slice must be declared pre-existing with --pre-existing-done.\n'
    );
  }
  if (SUMMARY_REASONS.includes(failure.kind)) {
    return (
      head +
      `the slice summary belongs in ${path.basename(logPath)} under the '## Slice summaries' section, as ONE fenced '${SUMMARY_ROOT_KEY}:' block per DONE slice.\n` +
      `the rule: the six-field summary contract is mandatory for every tracker that declares the '## Slice summaries' section; \`decisions\` must be a NON-EMPTY list, a MEASURED counter is a NON-NEGATIVE whole number (0 INCLUDED), an unavailable counter is NULL and must be named by a decision that states why, and the counter is named '${SUMMARY_COUNTER_KEY}', NEVER '${REFUSED_COUNTER_KEY}'.\n`
    );
  }
  return (
    head +
    `the ledger belongs in ${path.basename(logPath)} and is written by: node ${WRITER_RELPATH} --plan ${planPath} --slice ${failure.slice_id ?? '<slice-id>'} --plan-id ${planId}\n` +
    'the rule: a disabled OpenTelemetry layer does not exempt a slice from its ledger; the ledger is the repo-owned measurement and layer A is optional.\n'
  );
}

/**
 * Runs the gate.
 *
 * @param {string[]} argv The arguments after the script path.
 * @returns {number} The exit code.
 * @example
 * main(['--json', '--plan', 'plans/x.plans.md']);
 * // => 0
 */
export function main(argv) {
  const options = parseArgs(argv);
  if (!isNonEmptyString(options.plan)) {
    process.stderr.write('the flag --plan is required\n');
    return 2;
  }
  const planPath = path.resolve(options.plan);
  if (!existsSync(planPath)) {
    process.stderr.write(`the plan file does not exist: ${planPath}\n`);
    return 2;
  }
  const planId = planStem(planPath);
  const logPath = isNonEmptyString(options.logs)
    ? path.resolve(options.logs)
    : companionLogPath(planPath);
  const planText = readFileSync(planPath, 'utf8');
  const tracker = readTrackerSlices(planText);
  const { preExisting, marker } = measurePreExisting(tracker, options.preExistingDone);
  const preExistingSet = new Set(preExisting);
  const logText = existsSync(logPath) ? readFileSync(logPath, 'utf8') : '';
  const blocks = extractLedgerBlocks(logText);
  const summaryBlocks = extractSummaryBlocks(logText);
  const summaryContract = declaresSliceSummaries(logText)
    ? SUMMARY_CONTRACT_ENFORCED
    : SUMMARY_CONTRACT_NOT_DECLARED;

  const failures = [];
  for (const entry of blocks) {
    if (entry.block === null) {
      failures.push({
        slice_id: null,
        kind: 'unattributable-ledger',
        detail: `a ledger block of the companion log carries no parsable slice id: ${entry.error ?? 'the block does not parse'}`,
      });
      continue;
    }
    if (!isNonEmptyString(entry.block.slice_id)) {
      failures.push({
        slice_id: null,
        kind: 'unattributable-ledger',
        detail: 'a ledger block of the companion log declares no slice id and is attributed to no slice',
      });
    }
  }

  const inScope = [];
  for (const entry of tracker.slices) {
    if (!isDone(entry)) continue;
    if (preExistingSet.has(entry.slice_id)) continue;
    inScope.push(entry.slice_id);
  }

  // WHY THE VACUITY IS A FAILURE (R3): a gate that checked NOTHING must not
  // present itself as a gate that VERIFIED something. The vacuous path is
  // REMOVED, not guarded: a zero-slice scope FAILS with its named reason and
  // can never be green.
  if (inScope.length === 0) {
    failures.push({
      slice_id: null,
      kind: VACUITY_REASON,
      detail:
        'the tracker carries no DONE slice in scope of the ledger contract, so the gate verified nothing',
    });
  }

  for (const sliceId of inScope) {
    failures.push(...checkSlice({ sliceId, planId, blocks }).failures);
  }

  // THE SUMMARY CONTRACT IS OPT-IN (R7): only a companion log that DECLARES
  // the `## Slice summaries` section is held to the six-field contract.
  let summariesChecked = 0;
  if (summaryContract === SUMMARY_CONTRACT_ENFORCED) {
    const verdict = checkSummaries({
      requiredSliceIds: inScope,
      trackerSliceIds: tracker.slices.map((entry) => entry.slice_id),
      summaryBlocks,
    });
    summariesChecked = verdict.checked;
    failures.push(...verdict.failures);
  }

  const report = {
    pass: failures.length === 0,
    plan: planPath,
    logs: logPath,
    plan_id: planId,
    activation_marker: marker,
    in_scope: inScope,
    pre_existing_done: preExisting,
    failures,
    checked: inScope.length,
    verdict: failures.length === 0 ? 'VERIFIED' : 'REFUSED',
    summary_contract: summaryContract,
    summary_blocks: summaryBlocks.length,
    summaries_checked: summariesChecked,
  };
  process.stdout.write(`${JSON.stringify(report)}\n`);
  if (failures.length > 0) {
    const context = { logPath, planPath, planId };
    for (const failure of failures) {
      process.stderr.write(refusalMessage(failure, context));
    }
  }
  return failures.length === 0 ? 0 : 1;
}

const invokedDirectly =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
/* istanbul ignore next -- the CLI entry path writes the report to standard output and is proved by the child-process lanes of the home, not from inside the process. */
if (invokedDirectly) {
  process.exitCode = main(process.argv.slice(2));
}

export {
  ACTIVATION_MARKER_KEY,
  BUILT_IN_ACTIVATION_MARKER,
  REPO_ROOT,
  REFUSED_COUNTER_KEY,
  SUMMARY_CONTRACT_ENFORCED,
  SUMMARY_CONTRACT_NOT_DECLARED,
  SUMMARY_COUNTER_KEY,
  SUMMARY_FIELDS,
  SUMMARY_OUTCOMES,
  SUMMARY_REASONS,
  SUMMARY_ROOT_KEY,
  VACUITY_REASON,
};
