#!/usr/bin/env node
/**
 * @module log-compaction
 * @description The compaction tool of the NeatRacing lane: it rewrites a
 * companion log into ONE six-field slice summary per slice, under the
 * `## Slice summaries` heading it EMITS, and it records a byte and line
 * accounting instead of any digest.
 *
 * Slice: TR-S3-compact of `plans/completed/telemetry-repair.plans.md`.
 * Acceptance criterion implemented by this module: AC-03B.
 *
 * THE ENTRY POINT: `compactLog({ logPath, summaries, cwd })` returns the report
 * `{ status, refusal, uncommitted_lines, summary_count, bytes_before,
 * bytes_after, lines_before, lines_after }`, whose `status` is `'compacted'` or
 * `'refused'` and whose `refusal` is a string on refusal and `null` otherwise.
 *   - `logPath`   - the absolute path of the log file to compact.
 *   - `summaries` - the caller-supplied per-slice six-field summaries. THE TOOL
 *                   WRITES WHAT IT IS GIVEN AND NEVER SYNTHESIZES A SUMMARY: a
 *                   summary that breaks the published contract is REFUSED, not
 *                   repaired and not invented.
 *   - `cwd`       - the absolute directory the git measurement runs in.
 *
 * THE PROMISE-SHAPED CONTRACT: the published entry point returns a PROMISE, so
 * the module exposes an `async` wrapper over the synchronous implementation the
 * command line uses.
 *
 * THE REFUSAL PATH: the compaction STOPS IN A STABLE STATE AND RECORDS THE
 * REFUSAL instead of proceeding whenever the region it would rewrite still
 * carries uncommitted bytes. A refusal NEVER WRITES: the log is left
 * BYTE-FOR-BYTE UNCHANGED, and the report carries the honest accounting of the
 * untouched file.
 *
 * THE MEASUREMENT CONTRACT: the size of the uncommitted region is RE-MEASURED
 * AT THE MOMENT OF EVERY CALL through `git diff HEAD --numstat`, so the figure
 * is never a carried-forward constant. A region that git cannot measure - an
 * untracked file, a binary file, a directory that is not a repository - is
 * REFUSED rather than assumed clean.
 *
 * THE ACCOUNTING CONTRACT: the compaction records the BYTE and LINE accounting
 * before and after, and it records NOTHING ELSE. There is no digest of any kind
 * in the compacted file: the accounting is the only measurement it carries.
 *
 * THE ARCHIVE CONTRACT: the compaction keeps NO raw archive of the removed
 * narrative. The narrative is replaced, not archived, so the stale pointer text
 * and the retired counter spelling cannot survive the rewrite. The compacted
 * file is built ONLY from the supplied summaries and the accounting.
 *
 * THE SIZE CONTRACT: the compacted file is STRICTLY SMALLER than the log it
 * replaces, and that invariant is ENFORCED BY THE TOOL rather than assumed
 * from arithmetic. The settled rendering is measured against the source it
 * replaces, and a rendering that would NOT be strictly smaller REFUSES the
 * compaction BEFORE any write, so the log is left byte-for-byte unchanged.
 *
 * THE GUARD CONTRACT: the compaction REFUSES - BEFORE any write, with the log
 * left byte-for-byte unchanged - whenever the RENDERED output would carry a
 * forbidden token or a bare hex digest run of 32 to 64 characters. The
 * forbidden tokens are compared CASE-INSENSITIVELY: the haystack AND the token
 * are both lowercased before the comparison, so a token that carries an
 * upper-case spelling fires like every other token, and the refusal names the
 * token in its ORIGINAL spelling so the message stays recognisable. The hex
 * guard runs on the RENDERED output and not on the source log, because the
 * dropped narrative never reaches the compacted file.
 *
 * THE SUMMARY CONTRACT: every emitted block is a `slice_summary:` mapping that
 * carries the `slice_id` and the six content fields - `outcome`, `decisions`,
 * `duration_ms`, `context_tokens`, `tool_executions` and `evidence`. The
 * counter is named `tool_executions`, NEVER `tool_calls`. The rules are the
 * ones the `slice-ledger` gate enforces, so a summary the gate would refuse is
 * refused here as well, BEFORE anything is written.
 *
 * THE COMMAND LINE:
 *
 *   node scripts/telemetry/log-compaction.mjs \
 *     --log <path> --summaries <jsonPath> [--cwd <dir>]
 *
 *   --log       REQUIRED. The log file to compact.
 *   --summaries REQUIRED. A JSON file carrying the ARRAY of per-slice
 *                summaries to write.
 *   --cwd       OPTIONAL. The directory the git measurement runs in; it
 *                defaults to the repository root.
 *
 * BOTH FLAG SPELLINGS ARE ACCEPTED: `--log <path>` and `--log=<path>` are the
 * same flag, because a caller that builds a command line by hand and a caller
 * that builds one from a dictionary must not disagree about it.
 *
 * THE EXIT CONTRACT: the command exits 0 when it compacted the log and
 * NON-ZERO when it refused it or when the command line was wrong. A refusal
 * NEVER writes a byte.
 *
 * @example
 * node scripts/telemetry/log-compaction.mjs \
 *   --log plans/neatracing-voxel-racer.logs.md \
 *   --summaries tmp/neatracing-summaries.json
 */

import { spawnSync } from 'node:child_process';
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));

/**
 * The root directory of the repository the tool runs in.
 *
 * The measurement of the uncommitted region runs in this directory unless the
 * caller names another one, so it is the default `--cwd` of the command line.
 *
 * @example
 * REPO_ROOT;
 * // => the absolute path of the repository root
 */
const REPO_ROOT = path.resolve(HERE, '..', '..');

/** The heading the compaction EMITS to declare the six-field summary contract. */
const SUMMARY_HEADING = '## Slice summaries';
/** The root key of an emitted summary block. */
const SUMMARY_ROOT_KEY = 'slice_summary';
/** The heading the compaction EMITS to carry the byte and line accounting. */
const ACCOUNTING_HEADING = '## Compaction accounting';
/** The fence language of an emitted summary block. */
const FENCE_LANGUAGE = 'yaml';
/** The six CONTENT fields every emitted summary carries. */
const SUMMARY_CONTENT_FIELDS = Object.freeze([
  'outcome',
  'decisions',
  'duration_ms',
  'context_tokens',
  'tool_executions',
  'evidence',
]);
/** The counter name the published vocabulary demands. */
const COUNTER_KEY = 'tool_executions';
/** The counter name the published vocabulary refuses. */
const REFUSED_COUNTER_KEY = 'tool_calls';
/** The legal outcomes of an emitted summary. */
const SUMMARY_OUTCOMES = Object.freeze(['pass', 'fail', 'partial', 'skipped']);
/** The three numeric COUNTER fields of an emitted summary. */
const SUMMARY_COUNTER_FIELDS = Object.freeze([
  'duration_ms',
  'context_tokens',
  COUNTER_KEY,
]);
/** The four ACCOUNTING keys the report and the compacted file carry. */
const ACCOUNTING_KEYS = Object.freeze([
  'bytes_before',
  'bytes_after',
  'lines_before',
  'lines_after',
]);
/**
 * The tokens the compacted file must NEVER carry.
 *
 * The retired counter spelling and the stale pointer text are here because the
 * compaction is what removes them from the log body, and the hash tokens are
 * here because the accounting replaces every digest the log used to carry.
 */
const FORBIDDEN_OUTPUT_TOKENS = Object.freeze([
  'sha256',
  'sha1',
  'md5',
  'digest',
  REFUSED_COUNTER_KEY,
  'TR-S1-red',
]);
/**
 * The pattern of a BARE hex digest run the compacted file must NEVER carry.
 *
 * A bare run is a digest with no algorithm token beside it, so the forbidden
 * token list - which covers the algorithm NAMES - cannot see it. The pattern is
 * the one the red contract names: a run of 32 to 64 hex characters bounded by
 * word boundaries.
 */
const HEX_DIGEST_PATTERN = /\b[0-9a-f]{32,64}\b/i;
/** The title used when the source log carries no usable title of its own. */
const FALLBACK_TITLE = 'Compacted log';
/** The number of attempts the accounting takes to settle on its own size. */
const ACCOUNTING_SETTLE_ATTEMPTS = 8;
/** The buffer the git measurement may fill before it is truncated. */
const GIT_OUTPUT_BUFFER = 4 * 1024 * 1024;
/**
 * The names a decision entry may use to name ONE counter EXPLICITLY.
 *
 * The first alias of every counter is the field name itself; the second is the
 * SINGULAR stem, so a decision that writes `context-token` names the
 * `context_tokens` counter.
 */
const COUNTER_NAME_ALIASES = Object.freeze({
  duration_ms: ['duration_ms', 'duration'],
  context_tokens: ['context_tokens', 'context_token'],
  tool_executions: ['tool_executions', 'tool_execution'],
});
/** The markers a decision entry must carry to STATE WHY a counter is null. */
const UNAVAILABILITY_MARKERS = Object.freeze([
  'unavailable',
  'not_available',
  'not_measurable',
  'not_measured',
  'not_reported',
  'unknown',
  'no_data',
]);

/**
 * Tells whether a value is a non-empty string.
 *
 * @param {unknown} value The value to test.
 * @returns {boolean} True when the value is a non-empty string.
 * @example
 * isNonEmptyString('pass');
 * // => true
 */
function isNonEmptyString(value) {
  return typeof value === 'string' && value.trim().length > 0;
}

/**
 * Tells whether a value is a REAL plain object.
 *
 * @param {unknown} value The value to test.
 * @returns {boolean} True for a real plain object.
 * @example
 * isPlainObject({ a: 1 });
 * // => true
 */
function isPlainObject(value) {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

/**
 * Normalizes a decision entry so a counter name is matched on ONE form.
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
 * Formats any scalar as a YAML scalar.
 *
 * A string is ALWAYS quoted, so a value that carries a colon can never be read
 * as a mapping by the shared parser of `scripts/telemetry/ledger-state.mjs`.
 *
 * @param {unknown} value The value to format.
 * @returns {string} The formatted scalar.
 * @example
 * formatScalar('a decision');
 * // => "'a decision'"
 */
function formatScalar(value) {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') return Number.isFinite(value) ? String(value) : 'null';
  if (typeof value === 'string') {
    if (/[\u0000-\u001f\u007f]/.test(value)) return JSON.stringify(value);
    return `'${value.replace(/'/g, "''")}'`;
  }
  return 'null';
}

/**
 * Reads the evidence field of a summary as a list of pointers.
 *
 * @param {unknown} evidence The evidence field.
 * @returns {string[]} The evidence pointers.
 * @example
 * evidenceEntries('a pointer');
 * // => ['a pointer']
 */
function evidenceEntries(evidence) {
  if (Array.isArray(evidence)) return evidence.map((entry) => String(entry));
  return [String(evidence)];
}

/**
 * Checks one summary against the published six-field contract.
 *
 * The rules are the ones the `slice-ledger` gate enforces, so a summary the
 * gate would refuse is refused here too, BEFORE anything is written.
 *
 * @param {unknown} summary The summary to check.
 * @returns {string[]} The reasons the summary is refused.
 * @example
 * validateSummary({ slice_id: 'S-1' });
 * // => ['the summary carries no `outcome` field', ...]
 */
function validateSummary(summary) {
  const reasons = [];
  if (!isPlainObject(summary)) return ['the summary carries no mapping'];
  if (Object.prototype.hasOwnProperty.call(summary, REFUSED_COUNTER_KEY)) {
    reasons.push(
      `the counter \`${REFUSED_COUNTER_KEY}\` is refused; the counter is named \`${COUNTER_KEY}\``,
    );
  }
  if (!isNonEmptyString(summary.slice_id)) {
    reasons.push('the summary carries no non-empty `slice_id`');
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
  } else if (!Array.isArray(summary.decisions) || summary.decisions.length === 0) {
    reasons.push('the field `decisions` must be a NON-EMPTY list of the decisions the slice took');
  } else if (summary.decisions.some((entry) => !isNonEmptyString(entry))) {
    reasons.push('every entry of the field `decisions` must be a non-empty string');
  } else {
    for (const entry of summary.decisions) decisionEntries.push(entry);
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
  for (const field of SUMMARY_COUNTER_FIELDS) {
    if (!Object.prototype.hasOwnProperty.call(summary, field)) {
      reasons.push(`the summary carries no \`${field}\` field`);
      continue;
    }
    const value = summary[field];
    if (value === null) continue;
    if (typeof value !== 'number' || !Number.isInteger(value) || value < 0) {
      reasons.push(
        `the field \`${field}\` must be a MEASURED NON-NEGATIVE whole number (0 INCLUDED) or null`,
      );
    }
  }
  for (const field of SUMMARY_COUNTER_FIELDS) {
    if (!Object.prototype.hasOwnProperty.call(summary, field)) continue;
    if (summary[field] !== null) continue;
    const named = decisionEntries.some(
      (entry) => namesCounter(entry, field) && statesUnavailability(entry),
    );
    if (!named) {
      reasons.push(
        `the field \`${field}\` is null and no decision names it and states why the counter is unavailable`,
      );
    }
  }
  for (const field of SUMMARY_CONTENT_FIELDS) {
    const value = summary[field];
    if (typeof value !== 'string') continue;
    if (/[\r\n]/.test(value)) {
      reasons.push(`the field \`${field}\` carries a line break, which the emitted YAML cannot carry`);
    }
  }
  return reasons;
}

/**
 * Checks the whole set of summaries the caller supplied.
 *
 * @param {unknown} summaries The summaries to check.
 * @returns {{ valid: boolean, errors: string[] }} The verdict and its reasons.
 * @example
 * validateSummaries([]);
 * // => { valid: false, errors: ['no per-slice summary was supplied'] }
 */
function validateSummaries(summaries) {
  const errors = [];
  if (!Array.isArray(summaries) || summaries.length === 0) {
    return {
      valid: false,
      errors: ['no per-slice summary was supplied'],
    };
  }
  summaries.forEach((summary, index) => {
    const reasons = validateSummary(summary);
    for (const reason of reasons) {
      const sliceId = isPlainObject(summary) && isNonEmptyString(summary.slice_id)
        ? String(summary.slice_id)
        : `#${index + 1}`;
      errors.push(`the summary ${sliceId}: ${reason}`);
    }
  });
  const sliceIds = summaries
    .filter((summary) => isPlainObject(summary) && isNonEmptyString(summary.slice_id))
    .map((summary) => String(summary.slice_id).trim());
  for (const sliceId of new Set(sliceIds)) {
    if (sliceIds.filter((id) => id === sliceId).length > 1) {
      errors.push(`the slice ${sliceId} carries more than one summary`);
    }
  }
  return { valid: errors.length === 0, errors };
}

/**
 * Renders one summary block as the body of a fenced YAML block.
 *
 * @param {Record<string, unknown>} summary The summary to render.
 * @returns {string} The rendered YAML body.
 * @example
 * renderSummaryBody({ slice_id: 'S-1', outcome: 'pass' });
 * // => "slice_summary:\n  slice_id: 'S-1'\n  outcome: 'pass'"
 */
function renderSummaryBody(summary) {
  const lines = [`${SUMMARY_ROOT_KEY}:`];
  lines.push(`  slice_id: ${formatScalar(summary.slice_id)}`);
  lines.push(`  outcome: ${formatScalar(summary.outcome)}`);
  lines.push('  decisions:');
  for (const entry of summary.decisions) {
    lines.push(`    - ${formatScalar(entry)}`);
  }
  lines.push(`  duration_ms: ${formatScalar(summary.duration_ms)}`);
  lines.push(`  context_tokens: ${formatScalar(summary.context_tokens)}`);
  lines.push(`  ${COUNTER_KEY}: ${formatScalar(summary[COUNTER_KEY])}`);
  lines.push('  evidence:');
  for (const entry of evidenceEntries(summary.evidence)) {
    lines.push(`    - ${formatScalar(entry)}`);
  }
  return lines.join('\n');
}

/**
 * Renders the whole compacted log.
 *
 * The `## Slice summaries` heading is emitted OUTSIDE every fence, because the
 * heading IS the opt-in trigger the `slice-ledger` gate reads, and the summary
 * blocks live INSIDE their fences, because that is where the gate reads them.
 *
 * @param {{ title: string, summaries: Record<string, unknown>[], accounting: Record<string, number> }} request The render request.
 * @returns {string} The compacted log text.
 * @example
 * renderCompactedLog({ title: 'Log', summaries: [], accounting: {} });
 * // => '# Log\n\n## Slice summaries\n...'
 */
function renderCompactedLog({ title, summaries, accounting }) {
  const lines = [`# ${title}`, '', SUMMARY_HEADING, ''];
  for (const summary of summaries) {
    lines.push(`\`\`\`${FENCE_LANGUAGE}`);
    lines.push(renderSummaryBody(summary));
    lines.push('```');
    lines.push('');
  }
  lines.push(ACCOUNTING_HEADING, '');
  for (const key of ACCOUNTING_KEYS) {
    lines.push(`- ${key}: ${accounting[key]}`);
  }
  lines.push('');
  return lines.join('\n');
}

/**
 * Renders the compacted log with an accounting that has settled on its own size.
 *
 * The compacted file carries its OWN size, so the size is a fixed point: the
 * rendering is repeated until the accounting it carries measures the rendering
 * it produced. The loop is bounded, and the accounting that is reported is the
 * accounting that was MEASURED from the file on disk, so the report is always
 * the truth about the bytes that were written.
 *
 * @param {{ title: string, summaries: Record<string, unknown>[], bytesBefore: number, linesBefore: number }} request The render request.
 * @returns {{ text: string, bytesAfter: number, linesAfter: number }} The settled rendering.
 * @example
 * renderWithSettledAccounting({ title: 'Log', summaries: [], bytesBefore: 10, linesBefore: 2 });
 * // => { text: '...', bytesAfter: 120, linesAfter: 12 }
 */
function renderWithSettledAccounting({ title, summaries, bytesBefore, linesBefore }) {
  let bytesAfter = 0;
  let linesAfter = 0;
  let text = '';
  for (let attempt = 0; attempt < ACCOUNTING_SETTLE_ATTEMPTS; attempt += 1) {
    text = renderCompactedLog({
      title,
      summaries,
      accounting: {
        bytes_before: bytesBefore,
        bytes_after: bytesAfter,
        lines_before: linesBefore,
        lines_after: linesAfter,
      },
    });
    const measuredBytes = Buffer.byteLength(text, 'utf8');
    const measuredLines = text.split(/\r?\n/).length;
    if (measuredBytes === bytesAfter && measuredLines === linesAfter) {
      return { text, bytesAfter, linesAfter };
    }
    bytesAfter = measuredBytes;
    linesAfter = measuredLines;
  }
  return { text, bytesAfter, linesAfter };
}

/**
 * Measures the byte and line accounting of a log file.
 *
 * @param {string} logPath The absolute path of the log file.
 * @returns {{ bytes: number, lines: number, error: string | null }} The accounting.
 * @example
 * measureAccounting('/tmp/log.md');
 * // => { bytes: 1024, lines: 40, error: null }
 */
function measureAccounting(logPath) {
  try {
    const text = readFileSync(logPath, 'utf8');
    return {
      bytes: statSync(logPath).size,
      lines: text.split(/\r?\n/).length,
      error: null,
    };
  } catch (error) {
    return {
      bytes: 0,
      lines: 0,
      error: error instanceof Error ? error.message : String(error),
    };
  }
}

/**
 * Converts a path into the POSIX spelling git expects in a pathspec.
 *
 * @param {string} value The path to convert.
 * @returns {string} The POSIX path.
 * @example
 * toPosixPath('plans\\log.md');
 * // => 'plans/log.md'
 */
function toPosixPath(value) {
  return String(value ?? '').split(path.sep).join('/');
}

/**
 * Runs one git command inside the measurement directory.
 *
 * @param {string} cwd The directory the command runs in.
 * @param {string[]} args The git arguments.
 * @returns {{ status: number | null, stdout: string, stderr: string }} The result.
 * @example
 * runGit('/tmp/repo', ['status', '--porcelain']);
 * // => { status: 0, stdout: '', stderr: '' }
 */
function runGit(cwd, args) {
  const spawned = spawnSync('git', args, {
    cwd,
    encoding: 'utf8',
    maxBuffer: GIT_OUTPUT_BUFFER,
  });
  return {
    status: spawned.status,
    stdout: spawned.stdout ?? '',
    stderr: spawned.stderr ?? '',
  };
}

/**
 * MEASURES the size of the uncommitted region of a log file, AT THE MOMENT OF
 * THE CALL.
 *
 * The measurement is `git diff HEAD --numstat`, so it counts every line that
 * differs from the committed baseline - staged and unstaged alike - and it is
 * never a carried-forward constant. A region git cannot measure is REPORTED as
 * unmeasurable rather than assumed clean.
 *
 * @param {{ cwd: string, logPath: string }} request The measurement request.
 * @returns {{ measurable: boolean, untracked: boolean, lines: number, reason: string | null }} The measurement.
 * @example
 * measureUncommittedLines({ cwd: '/tmp/repo', logPath: '/tmp/repo/log.md' });
 * // => { measurable: true, untracked: false, lines: 0, reason: null }
 */
export function measureUncommittedLines({ cwd, logPath }) {
  const relative = toPosixPath(path.relative(cwd, logPath));
  const tracked = runGit(cwd, ['ls-files', '--error-unmatch', '--', relative]);
  if (tracked.status !== 0) {
    return {
      measurable: false,
      untracked: true,
      lines: 0,
      reason: `the region "${relative}" is not tracked by git, so its uncommitted bytes have no committed baseline`,
    };
  }
  const diff = runGit(cwd, ['diff', 'HEAD', '--numstat', '--', relative]);
  if (diff.status !== 0) {
    return {
      measurable: false,
      untracked: false,
      lines: 0,
      reason: `git diff HEAD --numstat failed: ${String(diff.stderr).trim().split(/\r?\n/)[0] ?? ''}`,
    };
  }
  let lines = 0;
  for (const row of String(diff.stdout).split(/\r?\n/)) {
    const trimmed = row.trim();
    if (trimmed.length === 0) continue;
    const [addedText, deletedText] = trimmed.split('\t');
    const added = Number.parseInt(addedText ?? '', 10);
    const deleted = Number.parseInt(deletedText ?? '', 10);
    if (!Number.isFinite(added) || !Number.isFinite(deleted)) {
      return {
        measurable: false,
        untracked: false,
        lines: 0,
        reason: `the region "${relative}" is binary, so its uncommitted bytes cannot be measured as lines`,
      };
    }
    lines += Math.abs(added) + Math.abs(deleted);
  }
  return { measurable: true, untracked: false, lines, reason: null };
}

/**
 * Derives the title of the compacted log from the log it replaces.
 *
 * The title is the ONLY text of the source that survives the rewrite, so a
 * title that carries a forbidden token is replaced by the generic title rather
 * than written.
 *
 * @param {string} sourceText The source log text.
 * @returns {string} The title of the compacted log.
 * @example
 * deriveTitle('# Log\n\nbody');
 * // => 'Log'
 */
function deriveTitle(sourceText) {
  const match = /^#[ \t]+(.+?)[ \t]*$/m.exec(String(sourceText ?? ''));
  if (match === null) return FALLBACK_TITLE;
  const title = String(match[1]).trim();
  if (title.length === 0) return FALLBACK_TITLE;
  return carriesForbiddenToken(title) ? FALLBACK_TITLE : title;
}

/**
 * Finds the first forbidden token a text carries.
 *
 * THE COMPARISON IS CASE-INSENSITIVE: the haystack AND the token are both
 * lowercased before the comparison, so a token that carries an upper-case
 * spelling fires like every other token. The token is returned in its
 * ORIGINAL spelling, so the refusal message names the offending token the way
 * the caller wrote it.
 *
 * @param {string} text The text to scan.
 * @returns {string | null} The offending token, or null when the text is clean.
 * @example
 * findForbiddenToken('the tool_executions counter');
 * // => null
 * @example
 * findForbiddenToken('THE OLD POINTER TR-S1-red WAS REMOVED.');
 * // => 'TR-S1-red'
 */
function findForbiddenToken(text) {
  const haystack = String(text ?? '').toLowerCase();
  for (const token of FORBIDDEN_OUTPUT_TOKENS) {
    if (haystack.includes(token.toLowerCase())) return token;
  }
  return null;
}

/**
 * Tells whether a text carries a forbidden token.
 *
 * @param {string} text The text to scan.
 * @returns {boolean} True when the text carries one.
 * @example
 * carriesForbiddenToken('clean');
 * // => false
 */
function carriesForbiddenToken(text) {
  return findForbiddenToken(text) !== null;
}

/**
 * Finds the first BARE hex digest run a text carries.
 *
 * A digest the compacted file carries is a digest the accounting is meant to
 * replace, so a bare run is refused the way a forbidden token is refused: the
 * compaction stops BEFORE any write.
 *
 * @param {string} text The text to scan.
 * @returns {string | null} The offending digest run, or null when the text is clean.
 * @example
 * findHexDigest('THE ACCOUNTING CARRIES NO DIGEST.');
 * // => null
 */
function findHexDigest(text) {
  const match = HEX_DIGEST_PATTERN.exec(String(text ?? ''));
  return match === null ? null : match[0];
}

/**
 * Measures the byte length of a rendered compaction.
 *
 * The measurement is the byte length of the SETTLED text, so it is the byte
 * length of exactly what the compaction would write.
 *
 * @param {string} text The rendered text.
 * @returns {number} The measured byte length.
 * @example
 * measureRenderedBytes('# Log');
 * // => 5
 */
function measureRenderedBytes(text) {
  return Buffer.byteLength(String(text ?? ''), 'utf8');
}

/**
 * Builds the report the compaction returns.
 *
 * @param {{ status: string, refusal: string | null, uncommitted_lines: number, summary_count: number, bytes_before: number, bytes_after: number, lines_before: number, lines_after: number }} request The report fields.
 * @returns {Record<string, unknown>} The report.
 * @example
 * buildReport({ status: 'refused' });
 * // => { status: 'refused', refusal: null, ... }
 */
function buildReport({
  status,
  refusal,
  uncommitted_lines,
  summary_count,
  bytes_before,
  bytes_after,
  lines_before,
  lines_after,
}) {
  return {
    status,
    refusal,
    uncommitted_lines,
    summary_count,
    bytes_before,
    bytes_after,
    lines_before,
    lines_after,
  };
}

/**
 * THE COMPACTION ITSELF: it rewrites the log into one six-field summary per
 * slice, or it refuses and leaves the log byte-for-byte unchanged.
 *
 * @param {{ logPath: string, summaries: unknown[], cwd: string }} request The compaction request.
 * @returns {Promise<Record<string, unknown>>} The report.
 * @example
 * await compactLog({ logPath: '/tmp/log.md', summaries, cwd: '/tmp/repo' });
 * // => { status: 'compacted', refusal: null, ... }
 */
export async function compactLog(request = {}) {
  return runCompaction(request);
}

/**
 * The synchronous body of the compaction.
 *
 * @param {{ logPath: string, summaries: unknown[], cwd: string }} request The compaction request.
 * @returns {Record<string, unknown>} The report.
 * @example
 * runCompaction({ logPath: '/tmp/log.md', summaries, cwd: '/tmp/repo' });
 * // => { status: 'compacted', refusal: null, ... }
 */
function runCompaction(request = {}) {
  const logPath = path.resolve(String(request.logPath ?? ''));
  const cwd = path.resolve(String(request.cwd ?? REPO_ROOT));
  const summaries = request.summaries;

  const before = measureAccounting(logPath);
  if (before.error !== null) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the log file "${logPath}" could not be read (${before.error}), so nothing was written.`,
      uncommitted_lines: 0,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  const measurement = measureUncommittedLines({ cwd, logPath });
  if (!measurement.measurable) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the uncommitted region of "${logPath}" could not be measured - ${measurement.reason} - so the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }
  if (measurement.lines > 0) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the region "${logPath}" carries ${measurement.lines} uncommitted line(s) that are not committed yet, so the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  const verdict = validateSummaries(summaries);
  if (!verdict.valid) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: ${verdict.errors.join('; ')}, so the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  const sourceText = readFileSync(logPath, 'utf8');
  const title = deriveTitle(sourceText);
  const rendered = renderWithSettledAccounting({
    title,
    summaries,
    bytesBefore: before.bytes,
    linesBefore: before.lines,
  });

  const offender = findForbiddenToken(rendered.text);
  if (offender !== null) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the compacted log would carry the forbidden token "${offender}", so the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  const digest = findHexDigest(rendered.text);
  if (digest !== null) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the compacted log would carry the hex digest "${digest}", so the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  const renderedBytes = measureRenderedBytes(rendered.text);
  if (renderedBytes >= before.bytes) {
    return buildReport({
      status: 'refused',
      refusal: `the compaction refused to run: the compacted log would be ${renderedBytes} bytes and the log it replaces is ${before.bytes} bytes, so the compaction would not shrink the log, and the log is left byte-for-byte unchanged.`,
      uncommitted_lines: measurement.lines,
      summary_count: 0,
      bytes_before: before.bytes,
      bytes_after: before.bytes,
      lines_before: before.lines,
      lines_after: before.lines,
    });
  }

  writeFileSync(logPath, rendered.text, 'utf8');
  const after = measureAccounting(logPath);
  return buildReport({
    status: 'compacted',
    refusal: null,
    uncommitted_lines: measurement.lines,
    summary_count: summaries.length,
    bytes_before: before.bytes,
    bytes_after: after.bytes,
    lines_before: before.lines,
    lines_after: after.lines,
  });
}

/**
 * Parses the command line of the compaction.
 *
 * @param {string[]} argv The arguments.
 * @returns {{ log: string | null, cwd: string | null, summaries: string | null, error: string | null }} The parsed options.
 * @example
 * parseArgs(['--log', 'a.md']);
 * // => { log: 'a.md', cwd: null, summaries: null, error: null }
 */
export function parseArgs(argv) {
  const options = { log: null, cwd: null, summaries: null, error: null };
  const args = Array.isArray(argv) ? argv.map((value) => String(value ?? '')) : [];
  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index];
    const separator = arg.indexOf('=');
    const flag = separator >= 0 ? arg.slice(0, separator) : arg;
    let value = separator >= 0 ? arg.slice(separator + 1) : null;
    if (value === null) {
      index += 1;
      value = index < args.length ? args[index] : null;
    }
    if (flag === '--log') options.log = value;
    else if (flag === '--cwd') options.cwd = value;
    else if (flag === '--summaries') options.summaries = value;
    else options.error = `the flag ${flag} is unknown`;
    if (options.error !== null) break;
  }
  return options;
}

/**
 * The command line of the compaction.
 *
 * @param {string[]} argv The arguments.
 * @returns {number} The exit code: 0 when the log was compacted, 1 when the compaction refused, 2 when the command line was wrong.
 * @example
 * main(['--log', 'a.md', '--summaries', 's.json']);
 * // => 0
 */
export function main(argv) {
  const options = parseArgs(argv);
  if (options.error !== null) {
    process.stderr.write(`${options.error}\n`);
    return 2;
  }
  if (options.log === null || options.summaries === null) {
    process.stderr.write(
      'the compaction needs --log <path> and --summaries <jsonPath>\n',
    );
    return 2;
  }
  const summariesPath = path.resolve(options.summaries);
  let summaries;
  try {
    summaries = JSON.parse(readFileSync(summariesPath, 'utf8'));
  } catch (error) {
    process.stderr.write(
      `the file ${summariesPath} carries no parsable JSON array of summaries: ${error instanceof Error ? error.message : String(error)}\n`,
    );
    return 2;
  }
  const logPath = path.resolve(options.log);
  const cwd = options.cwd === null ? REPO_ROOT : path.resolve(options.cwd);
  const report = runCompaction({ logPath, summaries, cwd });
  if (report.status === 'compacted') {
    process.stdout.write(
      `the log ${logPath} is compacted into ${report.summary_count} slice summary/summaries (${report.bytes_before} bytes became ${report.bytes_after} bytes)\n`,
    );
    return 0;
  }
  process.stderr.write(`${report.refusal}\n`);
  return 1;
}

const invokedDirectly =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invokedDirectly) {
  process.exitCode = main(process.argv.slice(2));
}

export { REPO_ROOT };
