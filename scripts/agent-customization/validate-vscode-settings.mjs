#!/usr/bin/env node
/**
 * @module validate-vscode-settings
 * @description The REQUIRED-SETTINGS VALIDATOR of slice TR-S3-settings (AC-03A).
 *
 * THE DEFECT THIS COMMAND CLOSES: the local `.vscode/settings.json` is
 * git-ignored (`.gitignore` ignores `/.vscode/*` except `/.vscode/mcp.json`),
 * so the required-settings contract was UNREVIEWABLE, and
 * `python.terminal.useEnvFile: true` was the ORIGIN of the ambient `.env`
 * that the terminal inherited, with NOTHING in the repository that could fail.
 *
 * THE TRACKED BASELINE: `scripts/agent-customization/vscode-settings.required.json`
 * is the reviewable source of truth. It declares two kinds of setting:
 *
 * - `required` — the exact value the local settings MUST hold. The validator
 *   compares the local settings against it and RECONCILES the drift in apply
 *   mode.
 * - `guarded` — a FORBIDDEN value the local settings must never hold. A guarded
 *   setting is OPERATOR-OWNED: the validator never writes it, never removes it
 *   and never repairs it, because a guarded value is a deliberate developer
 *   decision about the local editor environment.
 *
 * THE HARD FAILURE: a local value that equals a guarded `forbidden_value` is a
 * HARD FAILURE in BOTH modes — an error-severity issue with the named reason
 * token `guarded_value_present` and a non-zero exit code. The apply mode does
 * NOT paper over it: the ambient `.env` reactivation survives an apply, so the
 * failure stays loud instead of being silently repaired. The report names the
 * remediation (the `safe_value` of the guarded entry).
 *
 * THE SAFE APPLY: the apply mode writes the minimum and only what the tracked
 * baseline declares:
 *
 * - it writes ONLY the `required` keys and NEVER a forbidden value — the
 *   baseline itself is rejected when a required value equals a forbidden one,
 *   so a mis-edited baseline can never make the validator write the ambient
 *   `.env` reactivation;
 * - it NEVER touches a key the baseline does not declare, so the unrelated
 *   local settings survive untouched;
 * - it NEVER destroys a corrupt file: the original bytes are QUARANTINED to a
 *   `.bak` sibling and the file is then recreated;
 * - it writes ATOMICALLY through a temporary sibling file, so an interrupted
 *   run can never leave a half-written settings file behind;
 * - it is IDEMPOTENT: a second apply changes no byte.
 *
 * THE COMMAND NEVER CONTACTS THE NETWORK, never reads a secret and never
 * writes a secret: the baseline declares SETTINGS KEYS and VALUES only.
 *
 * THE COMMAND REFUSES AN UNKNOWN FLAG and refuses the conflicting
 * `--check --apply` pair: a mistyped option is an ERROR, not a silently
 * ignored token, so `--aply` can never change a byte by accident. A refused
 * flag exits `2` and changes NOTHING.
 *
 * THE COMMAND LINE:
 *
 *   node scripts/agent-customization/validate-vscode-settings.mjs [--json] [--check|--apply] [--settings-path=<path>] [--baseline=<path>]
 *
 * @example
 * node scripts/agent-customization/validate-vscode-settings.mjs --json --check
 * // => { "ok": false, "hard_failures": [ { "key": "python.terminal.useEnvFile", ... } ], ... }
 *
 * @example
 * node scripts/agent-customization/validate-vscode-settings.mjs --json --apply
 * // => { "ok": true, "applied": [ { "key": "chat.subagents.allowInvocationsFromSubagents", ... } ], ... }
 */
import {
  copyFileSync,
  existsSync,
  mkdirSync,
  readFileSync,
  renameSync,
  unlinkSync,
  writeFileSync,
} from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { issue, summarizeIssues, writeReport } from './customization-utils.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));

/** The root of the repository, resolved from the module location. */
export const REPO_ROOT = path.resolve(HERE, '..', '..');

/** The repo-relative path of the TRACKED required-settings baseline. */
export const BASELINE_RELPATH = 'scripts/agent-customization/vscode-settings.required.json';

/** The repo-relative path of the LOCAL settings file the baseline governs. */
export const DEFAULT_SETTINGS_RELPATH = '.vscode/settings.json';

/** The baseline schema version this validator understands. */
export const SUPPORTED_SCHEMA_VERSION = 1;

/** The exit code of a refused flag. */
export const EXIT_UNKNOWN_FLAG = 2;

/** The reason token of the hard failure a guarded setting raises. */
export const HARD_FAILURE_REASON = 'guarded_value_present';

/** The number of indentation spaces of the rendered settings file. */
const SETTINGS_INDENT = 2;

/**
 * Tells whether a value is a plain JSON object.
 *
 * @param {unknown} value The value to inspect.
 * @returns {boolean} True when the value is a plain object.
 * @example
 * isPlainObject({ a: 1 });
 * // => true
 */
function isPlainObject(value) {
  return (
    value !== null && typeof value === 'object' && !Array.isArray(value)
  );
}

/**
 * Compares two JSON values for deep equality.
 *
 * @param {unknown} left The left value.
 * @param {unknown} right The right value.
 * @returns {boolean} True when both values are structurally equal.
 * @example
 * jsonEqual({ a: [1] }, { a: [1] });
 * // => true
 */
export function jsonEqual(left, right) {
  if (left === right) return true;
  if (typeof left !== typeof right) return false;
  if (left === null || right === null) return false;
  if (Array.isArray(left) || Array.isArray(right)) {
    if (!Array.isArray(left) || !Array.isArray(right)) return false;
    if (left.length !== right.length) return false;
    return left.every((item, index) => jsonEqual(item, right[index]));
  }
  if (typeof left === 'object') {
    const leftKeys = Object.keys(left).sort();
    const rightKeys = Object.keys(right).sort();
    if (leftKeys.length !== rightKeys.length) return false;
    if (!leftKeys.every((key, index) => key === rightKeys[index])) return false;
    return leftKeys.every((key) => jsonEqual(left[key], right[key]));
  }
  return false;
}

/**
 * Parses the command line of the validator.
 *
 * Recognized flags: `--json`, `--check`, `--apply`, `--help` / `-h`,
 * `--settings-path=<value>` and `--baseline=<value>`. Every other token is
 * collected as UNKNOWN so the caller can refuse it.
 *
 * @param {string[]} argv The arguments after the script path.
 * @returns {{ json: boolean, check: boolean, apply: boolean, help: boolean, settingsPath: string|null, baselinePath: string|null, conflict: string|null, unknown: string[] }} The parsed options.
 * @example
 * parseArgs(['--json', '--apply', '--settings-path=.vscode/settings.json']);
 * // => { json: true, apply: true, check: false, ... }
 */
export function parseArgs(argv) {
  const options = {
    json: false,
    check: false,
    apply: false,
    help: false,
    settingsPath: null,
    baselinePath: null,
    conflict: null,
    unknown: [],
  };
  for (let index = 0; index < argv.length; index += 1) {
    const argument = String(argv[index]);
    if (argument === '--json') {
      options.json = true;
      continue;
    }
    if (argument === '--check') {
      options.check = true;
      continue;
    }
    if (argument === '--apply') {
      options.apply = true;
      continue;
    }
    if (argument === '--help' || argument === '-h') {
      options.help = true;
      continue;
    }
    if (argument.startsWith('--settings-path=')) {
      options.settingsPath = argument.slice('--settings-path='.length);
      continue;
    }
    if (argument === '--settings-path') {
      const value = argv[index + 1];
      if (value !== undefined) {
        options.settingsPath = value;
        index += 1;
        continue;
      }
      options.unknown.push(argument);
      continue;
    }
    if (argument.startsWith('--baseline=')) {
      options.baselinePath = argument.slice('--baseline='.length);
      continue;
    }
    if (argument === '--baseline') {
      const value = argv[index + 1];
      if (value !== undefined) {
        options.baselinePath = value;
        index += 1;
        continue;
      }
      options.unknown.push(argument);
      continue;
    }
    options.unknown.push(argument);
  }
  if (options.check && options.apply) {
    options.conflict = '--check and --apply are mutually exclusive';
  }
  return options;
}

/**
 * Reads the local settings file and tells the three states apart.
 *
 * @param {string} settingsPath The absolute settings path.
 * @returns {{ status: 'OK' | 'MISSING' | 'CORRUPT', value: Record<string, unknown>|null }} The read result.
 * @example
 * readSettings('C:\\repo\\.vscode\\settings.json');
 * // => { status: 'OK', value: { 'chat.subagents.allowInvocationsFromSubagents': true } }
 */
export function readSettings(settingsPath) {
  if (!existsSync(settingsPath)) return { status: 'MISSING', value: null };
  let text = '';
  try {
    text = readFileSync(settingsPath, 'utf8');
  } catch {
    return { status: 'CORRUPT', value: null };
  }
  try {
    const parsed = JSON.parse(text);
    if (!isPlainObject(parsed)) return { status: 'CORRUPT', value: null };
    return { status: 'OK', value: parsed };
  } catch {
    return { status: 'CORRUPT', value: null };
  }
}

/**
 * Loads the TRACKED baseline and checks that it is internally consistent.
 *
 * The baseline is the reviewable contract, so the validator checks the
 * contract itself: the schema version must be known, the required and the
 * guarded maps must exist, a guarded setting must declare a forbidden value
 * and a reason, a key may not be declared both as required and as guarded,
 * and the required value of a key may never equal the forbidden value of that
 * SAME key — the last rule is what makes it impossible for the validator to
 * write a forbidden value.
 *
 * @param {string} baselinePath The absolute path of the baseline file.
 * @returns {{ ok: boolean, baseline: { schema_version: unknown, settings_path: unknown, required: Record<string, unknown>, guarded: Record<string, unknown> }|null, issues: Array<{ severity: string, path: string, message: string }> }} The load result.
 * @example
 * loadBaseline('C:\\repo\\scripts\\agent-customization\\vscode-settings.required.json');
 * // => { ok: true, baseline: { schema_version: 1, ... }, issues: [] }
 */
export function loadBaseline(baselinePath) {
  const issues = [];
  let raw = null;
  try {
    raw = JSON.parse(readFileSync(baselinePath, 'utf8'));
  } catch {
    issues.push(
      issue(
        'error',
        baselinePath,
        'the tracked required-settings baseline is missing or is not valid JSON',
      ),
    );
    return { ok: false, baseline: null, issues };
  }
  if (!isPlainObject(raw)) {
    issues.push(
      issue(
        'error',
        baselinePath,
        'the tracked required-settings baseline is not a JSON object',
      ),
    );
    return { ok: false, baseline: null, issues };
  }
  if (raw.schema_version !== SUPPORTED_SCHEMA_VERSION) {
    issues.push(
      issue(
        'error',
        baselinePath,
        `the baseline declares schema_version ${JSON.stringify(raw.schema_version)} but this validator supports ${SUPPORTED_SCHEMA_VERSION}`,
      ),
    );
  }
  if (typeof raw.settings_path !== 'string' || raw.settings_path.trim() === '') {
    issues.push(
      issue('error', baselinePath, 'the baseline does not declare a settings_path'),
    );
  }
  const required = isPlainObject(raw.required) ? raw.required : {};
  const guarded = isPlainObject(raw.guarded) ? raw.guarded : {};
  if (!isPlainObject(raw.required)) {
    issues.push(
      issue('error', baselinePath, 'the baseline does not declare a required map'),
    );
  }
  if (!isPlainObject(raw.guarded)) {
    issues.push(
      issue('error', baselinePath, 'the baseline does not declare a guarded map'),
    );
  }
  for (const [key, value] of Object.entries(required)) {
    if (!Object.prototype.hasOwnProperty.call(guarded, key)) continue;
    issues.push(
      issue(
        'error',
        baselinePath,
        `the key ${key} is declared both as required and as guarded: a guarded key is operator-owned and is never written by the apply mode`,
      ),
    );
    const entry = guarded[key];
    if (isPlainObject(entry) && jsonEqual(value, entry.forbidden_value)) {
      issues.push(
        issue(
          'error',
          baselinePath,
          `the required value of ${key} is the forbidden value of the guarded setting ${key}: the validator must never be able to write a forbidden value`,
        ),
      );
    }
  }
  for (const [key, entry] of Object.entries(guarded)) {
    if (!isPlainObject(entry)) {
      issues.push(
        issue(
          'error',
          baselinePath,
          `the guarded setting ${key} does not declare a forbidden_value`,
        ),
      );
      continue;
    }
    if (!Object.prototype.hasOwnProperty.call(entry, 'forbidden_value')) {
      issues.push(
        issue(
          'error',
          baselinePath,
          `the guarded setting ${key} does not declare a forbidden_value`,
        ),
      );
    }
    if (
      entry.safe_value !== undefined &&
      jsonEqual(entry.safe_value, entry.forbidden_value)
    ) {
      issues.push(
        issue(
          'error',
          baselinePath,
          `the guarded setting ${key} declares the same value as its forbidden_value and its safe_value`,
        ),
      );
    }
    if (typeof entry.reason !== 'string' || entry.reason.trim() === '') {
      issues.push(
        issue(
          'error',
          baselinePath,
          `the guarded setting ${key} does not declare a reason`,
        ),
      );
    }
  }
  const baseline = {
    schema_version: raw.schema_version,
    settings_path: raw.settings_path,
    required,
    guarded,
  };
  const ok = issues.every((entry) => entry.severity !== 'error');
  return { ok, baseline, issues };
}

/**
 * Compares the local settings against the tracked baseline.
 *
 * The comparison is PURE: it never touches the file system.
 *
 * @param {{ required?: Record<string, unknown>, guarded?: Record<string, unknown> }} baseline The loaded baseline.
 * @param {Record<string, unknown>|null} current The local settings.
 * @returns {{ drift: Array<{ key: string, expected: unknown, actual: unknown, missing: boolean }>, guarded: Array<{ key: string, actual: unknown, forbidden_value: unknown, safe_value: unknown, reason: string }> }} The drift and the guarded violations.
 * @example
 * compareSettings(baseline, { 'python.terminal.useEnvFile': true });
 * // => { drift: [], guarded: [ { key: 'python.terminal.useEnvFile', ... } ] }
 */
export function compareSettings(baseline, current) {
  const settings = isPlainObject(current) ? current : {};
  const drift = [];
  const guarded = [];
  for (const [key, expected] of Object.entries(baseline?.required ?? {})) {
    const present = Object.prototype.hasOwnProperty.call(settings, key);
    if (!present) {
      drift.push({ key, expected, actual: undefined, missing: true });
      continue;
    }
    if (!jsonEqual(settings[key], expected)) {
      drift.push({ key, expected, actual: settings[key], missing: false });
    }
  }
  for (const [key, entry] of Object.entries(baseline?.guarded ?? {})) {
    if (!isPlainObject(entry)) continue;
    if (!Object.prototype.hasOwnProperty.call(settings, key)) continue;
    const actual = settings[key];
    if (!jsonEqual(actual, entry.forbidden_value)) continue;
    guarded.push({
      key,
      actual,
      forbidden_value: entry.forbidden_value,
      safe_value: entry.safe_value ?? null,
      reason: entry.reason ?? '',
    });
  }
  return { drift, guarded };
}

/**
 * Reconciles the local settings with the tracked baseline.
 *
 * The reconciliation is PURE and it is SAFE: it starts from a copy of the
 * local settings, it applies ONLY the `required` keys, and it NEVER touches a
 * guarded key — a guarded setting is operator-owned.
 *
 * @param {{ required?: Record<string, unknown> }} baseline The loaded baseline.
 * @param {Record<string, unknown>|null} current The local settings.
 * @returns {{ settings: Record<string, unknown>, changes: Array<{ key: string, from: unknown, to: unknown, missing: boolean }> }} The reconciled settings and the applied changes.
 * @example
 * reconcileSettings(baseline, { 'chat.subagents.allowInvocationsFromSubagents': false });
 * // => { settings: { 'chat.subagents.allowInvocationsFromSubagents': true }, changes: [ ... ] }
 */
export function reconcileSettings(baseline, current) {
  const settings = isPlainObject(current) ? { ...current } : {};
  const changes = [];
  for (const [key, expected] of Object.entries(baseline?.required ?? {})) {
    const present = Object.prototype.hasOwnProperty.call(settings, key);
    if (present && jsonEqual(settings[key], expected)) continue;
    changes.push({
      key,
      from: present ? settings[key] : undefined,
      to: expected,
      missing: !present,
    });
    settings[key] = expected;
  }
  return { settings, changes };
}

/**
 * Renders the settings as the exact bytes the command writes.
 *
 * @param {Record<string, unknown>} settings The settings.
 * @returns {string} The rendered text.
 * @example
 * renderSettings({ a: 1 });
 * // => '{\n  "a": 1\n}\n'
 */
export function renderSettings(settings) {
  return `${JSON.stringify(settings, null, SETTINGS_INDENT)}\n`;
}

/**
 * Writes the settings ATOMICALLY through a temporary sibling file.
 *
 * An interrupted run can therefore never leave a half-written settings file
 * behind: the temporary file is renamed over the target in one step.
 *
 * @param {string} settingsPath The absolute settings path.
 * @param {Record<string, unknown>} settings The settings to write.
 * @returns {void} Nothing.
 * @example
 * writeSettingsAtomic('C:\\repo\\.vscode\\settings.json', { a: 1 });
 * // => the file holds the rendered settings
 */
export function writeSettingsAtomic(settingsPath, settings) {
  mkdirSync(path.dirname(settingsPath), { recursive: true });
  const temporaryPath = `${settingsPath}.tmp-${process.pid}`;
  writeFileSync(temporaryPath, renderSettings(settings), 'utf8');
  try {
    renameSync(temporaryPath, settingsPath);
  } catch (error) {
    try {
      unlinkSync(temporaryPath);
    } catch {
      // The temporary file is already gone: the original failure is the one
      // that matters.
    }
    throw error;
  }
}

/**
 * Finds the free `.bak` sibling of the settings file.
 *
 * The quarantine never overwrites an earlier quarantine, so the evidence of
 * every corrupt file is kept.
 *
 * @param {string} settingsPath The absolute settings path.
 * @returns {string} The quarantine path.
 * @example
 * findQuarantinePath('C:\\repo\\.vscode\\settings.json');
 * // => 'C:\\repo\\.vscode\\settings.json.bak'
 */
export function findQuarantinePath(settingsPath) {
  const first = `${settingsPath}.bak`;
  if (!existsSync(first)) return first;
  for (let index = 1; index < 1000; index += 1) {
    const candidate = `${settingsPath}.bak.${index}`;
    if (!existsSync(candidate)) return candidate;
  }
  return first;
}

/**
 * Compares the local settings against the baseline and, in apply mode,
 * reconciles them.
 *
 * @param {{ baseline: { required?: Record<string, unknown>, guarded?: Record<string, unknown> }, baselinePath?: string, settingsPath: string, mode?: 'check' | 'apply' }} input The validator input.
 * @returns {Record<string, unknown>} The report. The `state` field is the read state of the settings file in check mode and the RESULTING state in apply mode (`OK`, `CREATED`, `UPDATED` or `QUARANTINED`).
 * @example
 * validateSettings({ baseline, settingsPath: 'C:\\repo\\.vscode\\settings.json', mode: 'check' });
 * // => { ok: false, counts: { errors: 1, warnings: 0 }, ... }
 */
export function validateSettings({
  baseline,
  baselinePath = BASELINE_RELPATH,
  settingsPath,
  mode = 'check',
}) {
  const issues = [];
  const current = readSettings(settingsPath);
  const comparison = compareSettings(baseline, current.value);
  const hardFailures = [];
  for (const entry of comparison.guarded) {
    hardFailures.push({
      key: entry.key,
      reason: HARD_FAILURE_REASON,
      actual: entry.actual,
      forbidden_value: entry.forbidden_value,
      safe_value: entry.safe_value,
      detail: entry.reason,
    });
    issues.push(
      issue(
        'error',
        settingsPath,
        `the guarded setting ${entry.key} is set to ${JSON.stringify(entry.actual)}: ${entry.reason}. HARD FAILURE (${HARD_FAILURE_REASON}): set ${entry.key} to ${JSON.stringify(entry.safe_value)} or remove it from ${settingsPath}; the apply mode never writes a guarded key`,
      ),
    );
  }
  const applied = [];
  const changed = [];
  const quarantined = [];
  let state = current.status;
  if (mode === 'apply') {
    if (current.status === 'CORRUPT') {
      const quarantinePath = findQuarantinePath(settingsPath);
      copyFileSync(settingsPath, quarantinePath);
      quarantined.push(quarantinePath);
      state = 'QUARANTINED';
    }
    const reconciliation = reconcileSettings(
      baseline,
      current.status === 'OK' ? current.value : {},
    );
    applied.push(...reconciliation.changes);
    if (current.status !== 'OK' || reconciliation.changes.length > 0) {
      writeSettingsAtomic(settingsPath, reconciliation.settings);
      changed.push(settingsPath);
      if (current.status === 'MISSING') state = 'CREATED';
      else if (current.status === 'OK') state = 'UPDATED';
    }
  } else {
    for (const entry of comparison.drift) {
      const actual = entry.missing
        ? 'absent'
        : `set to ${JSON.stringify(entry.actual)}`;
      issues.push(
        issue(
          'error',
          settingsPath,
          `the required setting ${entry.key} is ${actual} but the tracked baseline requires ${JSON.stringify(entry.expected)}`,
        ),
      );
    }
  }
  const baseReport = summarizeIssues('vscode settings', issues);
  return {
    ...baseReport,
    mode,
    baseline: {
      path: baselinePath,
      schema_version: baseline?.schema_version ?? null,
      settings_path: baseline?.settings_path ?? null,
      required: Object.keys(baseline?.required ?? {}),
      guarded: Object.keys(baseline?.guarded ?? {}),
    },
    settings_path: settingsPath,
    state,
    drift: comparison.drift,
    guarded: comparison.guarded,
    hard_failures: hardFailures,
    applied,
    changed,
    quarantined,
  };
}

/**
 * Prints the usage block of the validator.
 *
 * @returns {void} Nothing.
 * @example
 * printUsage();
 * // => the usage block on stdout
 */
export function printUsage() {
  process.stdout.write(
    [
      'Validate the local VS Code settings against the TRACKED required-settings baseline.',
      '',
      'Usage:',
      '  node scripts/agent-customization/validate-vscode-settings.mjs [--json] [--check|--apply] [--settings-path=<path>] [--baseline=<path>]',
      '',
      'Options:',
      '  --json                Write the machine-readable JSON report to stdout.',
      '  --check               Compare only and write NOTHING (the default).',
      '  --apply               Reconcile the local settings with the tracked baseline.',
      '  --settings-path=<p>   The local settings file (default: the baseline settings_path).',
      '  --baseline=<p>        The tracked baseline (default: scripts/agent-customization/vscode-settings.required.json).',
      '  --help, -h            Show this help text.',
      '',
    ].join('\n'),
    'utf8',
  );
}

/**
 * Runs the required-settings validator.
 *
 * @param {string[]} argv The arguments after the script path.
 * @returns {number} The exit code: `0` when the settings comply, `1` when they do not, `2` when a flag is refused.
 * @example
 * main(['--json', '--check']);
 * // => 1
 */
export function main(argv) {
  const options = parseArgs(argv);
  if (options.unknown.length > 0) {
    process.stderr.write(
      `${JSON.stringify({
        error: 'unknown_flag',
        unknown: options.unknown,
        detail:
          'the required-settings validator refuses an unknown flag: it changes NOTHING',
      })}\n`,
    );
    return EXIT_UNKNOWN_FLAG;
  }
  if (options.conflict !== null) {
    process.stderr.write(
      `${JSON.stringify({
        error: 'conflicting_flag',
        detail: `${options.conflict}: the validator changes NOTHING`,
      })}\n`,
    );
    return EXIT_UNKNOWN_FLAG;
  }
  if (options.help) {
    printUsage();
    return 0;
  }
  const mode = options.apply ? 'apply' : 'check';
  const baselinePath =
    options.baselinePath !== null
      ? path.resolve(REPO_ROOT, options.baselinePath)
      : path.join(REPO_ROOT, ...BASELINE_RELPATH.split('/'));
  const loaded = loadBaseline(baselinePath);
  if (!loaded.ok) {
    const baseReport = summarizeIssues('vscode settings', loaded.issues);
    writeReport(
      {
        ...baseReport,
        mode,
        baseline: { path: baselinePath },
        settings_path: null,
        state: 'UNKNOWN',
        drift: [],
        guarded: [],
        hard_failures: [],
        applied: [],
        changed: [],
        quarantined: [],
      },
      { json: options.json },
    );
    return 1;
  }
  const settingsPath =
    options.settingsPath !== null
      ? path.resolve(REPO_ROOT, options.settingsPath)
      : path.join(REPO_ROOT, ...String(loaded.baseline.settings_path).split('/'));
  const report = validateSettings({
    baseline: loaded.baseline,
    baselinePath,
    settingsPath,
    mode,
  });
  writeReport(report, { json: options.json });
  return report.ok ? 0 : 1;
}

const invokedDirectly =
  process.argv[1] !== undefined &&
  path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (invokedDirectly) {
  process.exitCode = main(process.argv.slice(2));
}
