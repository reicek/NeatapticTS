/**
 * @module validate-vscode-settings.test
 * @description Focused contract tests for the TRACKED required-settings
 * baseline and its validator (slice TR-S3-settings, AC-03A).
 *
 * THE DEFECT THESE TESTS LOCK DOWN: the local `.vscode/settings.json` is
 * git-ignored (`.gitignore` ignores `/.vscode/*` except `/.vscode/mcp.json`),
 * so the required-settings contract was UNREVIEWABLE, and
 * `python.terminal.useEnvFile: true` re-enabled the ambient `.env` in the
 * terminal with nothing in the repository that could fail.
 *
 * EVERY TEST RUNS AGAINST A TEMPORARY SETTINGS FILE, except the LAST block:
 * the real local `.vscode/settings.json` is READ by the "the real local VS
 * Code settings file" block below — it is the focused real-settings check of
 * slice TR-S3-settings — and it is NEVER written by this suite.
 */
import { afterEach, describe, expect, it, jest } from '@jest/globals';
import {
  existsSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  BASELINE_RELPATH,
  DEFAULT_SETTINGS_RELPATH,
  EXIT_UNKNOWN_FLAG,
  compareSettings,
  loadBaseline,
  main,
  readSettings,
  reconcileSettings,
  validateSettings,
} from './validate-vscode-settings.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..');
/** The absolute path of the TRACKED baseline that ships with the repository. */
const TRACKED_BASELINE_PATH = path.join(REPO_ROOT, ...BASELINE_RELPATH.split('/'));
/**
 * The absolute path of the REAL local settings file of THIS machine.
 *
 * The file is git-ignored (`.gitignore` ignores `/.vscode/*` except
 * `/.vscode/mcp.json`), so it is operator-owned and absent on a fresh clone.
 */
const REAL_SETTINGS_PATH = path.join(REPO_ROOT, ...DEFAULT_SETTINGS_RELPATH.split('/'));

/** A baseline that declares only the REQUIRED settings. */
const REQUIRED_ONLY_BASELINE = {
  schema_version: 1,
  settings_path: '.vscode/settings.json',
  required: { 'chat.subagents.allowInvocationsFromSubagents': true },
  guarded: {},
};

/** A baseline that ALSO guards the ambient `.env` reactivation. */
const GUARDED_BASELINE = {
  schema_version: 1,
  settings_path: '.vscode/settings.json',
  required: { 'chat.subagents.allowInvocationsFromSubagents': true },
  guarded: {
    'python.terminal.useEnvFile': {
      forbidden_value: true,
      safe_value: false,
      reason: 'the ambient .env must not be re-enabled in the terminal',
    },
  },
};

/** The temporary directories this suite created, cleaned up after every test. */
const temporaryRoots = [];

/**
 * Creates a temporary directory that the suite removes after the test.
 *
 * @returns {string} The absolute path of the temporary directory.
 * @example
 * makeTempDir();
 * // => 'C:\\Users\\dev\\AppData\\Local\\Temp\\vscode-settings-abc123'
 */
function makeTempDir() {
  const directory = mkdtempSync(path.join(os.tmpdir(), 'vscode-settings-'));
  temporaryRoots.push(directory);
  return directory;
}

/**
 * Writes a settings file inside a fresh temporary directory.
 *
 * @param {unknown} content The settings object, or the RAW text of a corrupt file.
 * @returns {string} The absolute path of the written settings file.
 * @example
 * writeTempSettings({ 'chat.subagents.allowInvocationsFromSubagents': true });
 * // => 'C:\\Users\\dev\\AppData\\Local\\Temp\\vscode-settings-abc123\\settings.json'
 */
function writeTempSettings(content) {
  const settingsPath = path.join(makeTempDir(), 'settings.json');
  const text =
    typeof content === 'string' ? content : `${JSON.stringify(content, null, 2)}\n`;
  writeFileSync(settingsPath, text, 'utf8');
  return settingsPath;
}

/**
 * Writes a baseline file inside a fresh temporary directory.
 *
 * @param {unknown} baseline The baseline object to serialize.
 * @returns {string} The absolute path of the written baseline file.
 * @example
 * writeTempBaseline({ schema_version: 1, required: {}, guarded: {} });
 * // => 'C:\\Users\\dev\\AppData\\Local\\Temp\\vscode-settings-abc123\\baseline.json'
 */
function writeTempBaseline(baseline) {
  const baselinePath = path.join(makeTempDir(), 'baseline.json');
  writeFileSync(baselinePath, `${JSON.stringify(baseline, null, 2)}\n`, 'utf8');
  return baselinePath;
}

afterEach(() => {
  jest.restoreAllMocks();
  while (temporaryRoots.length > 0) {
    rmSync(temporaryRoots.pop(), { recursive: true, force: true });
  }
});

describe('the tracked required-settings baseline', () => {
  it('ships a TRACKED baseline file in the repository', () => {
    expect(existsSync(TRACKED_BASELINE_PATH)).toBe(true);
  });

  it('declares the required subagent-invocation setting', () => {
    const loaded = loadBaseline(TRACKED_BASELINE_PATH);
    expect(loaded.baseline.required['chat.subagents.allowInvocationsFromSubagents']).toBe(true);
  });

  it('guards the python terminal env-file setting against the ambient .env', () => {
    const loaded = loadBaseline(TRACKED_BASELINE_PATH);
    expect(loaded.baseline.guarded['python.terminal.useEnvFile'].forbidden_value).toBe(true);
  });

  it('loads the tracked baseline without an error', () => {
    const loaded = loadBaseline(TRACKED_BASELINE_PATH);
    expect(loaded.ok).toBe(true);
  });

  it('rejects a baseline that requires a forbidden value', () => {
    const baselinePath = writeTempBaseline({
      schema_version: 1,
      settings_path: '.vscode/settings.json',
      required: { 'python.terminal.useEnvFile': true },
      guarded: {
        'python.terminal.useEnvFile': {
          forbidden_value: true,
          safe_value: false,
          reason: 'the ambient .env must not be re-enabled in the terminal',
        },
      },
    });
    expect(loadBaseline(baselinePath).ok).toBe(false);
  });

  it('rejects a baseline that declares the same key as required and as guarded', () => {
    const baselinePath = writeTempBaseline({
      schema_version: 1,
      settings_path: '.vscode/settings.json',
      required: { 'python.terminal.useEnvFile': false },
      guarded: {
        'python.terminal.useEnvFile': {
          forbidden_value: true,
          safe_value: false,
          reason: 'the ambient .env must not be re-enabled in the terminal',
        },
      },
    });
    expect(loadBaseline(baselinePath).ok).toBe(false);
  });

  it('rejects a guarded setting that declares no reason', () => {
    const baselinePath = writeTempBaseline({
      schema_version: 1,
      settings_path: '.vscode/settings.json',
      required: {},
      guarded: {
        'python.terminal.useEnvFile': { forbidden_value: true, safe_value: false },
      },
    });
    expect(loadBaseline(baselinePath).ok).toBe(false);
  });
});

describe('comparing the local settings against the baseline', () => {
  it('reports a missing required setting as drift', () => {
    const comparison = compareSettings(REQUIRED_ONLY_BASELINE, {
      'chat.tools.terminal.autoApprove': { 'npm install': true },
    });
    expect(comparison.drift).toHaveLength(1);
  });

  it('reports a mismatched required value as drift', () => {
    const comparison = compareSettings(REQUIRED_ONLY_BASELINE, {
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    expect(comparison.drift).toHaveLength(1);
  });

  it('reports no drift when the local settings already match the baseline', () => {
    const comparison = compareSettings(REQUIRED_ONLY_BASELINE, {
      'chat.subagents.allowInvocationsFromSubagents': true,
    });
    expect(comparison.drift).toHaveLength(0);
  });

  it('raises a hard failure when the ambient .env is reactivated', () => {
    const comparison = compareSettings(GUARDED_BASELINE, {
      'python.terminal.useEnvFile': true,
    });
    expect(comparison.guarded).toHaveLength(1);
  });

  it('accepts the safe value of the guarded setting', () => {
    const comparison = compareSettings(GUARDED_BASELINE, {
      'python.terminal.useEnvFile': false,
    });
    expect(comparison.guarded).toHaveLength(0);
  });

  it('does not report an absent guarded setting', () => {
    const comparison = compareSettings(GUARDED_BASELINE, {
      'chat.subagents.allowInvocationsFromSubagents': true,
    });
    expect(comparison.guarded).toHaveLength(0);
  });
});

describe('reading the local settings file', () => {
  it('reports a missing settings file as MISSING', () => {
    const settingsPath = path.join(makeTempDir(), 'settings.json');
    expect(readSettings(settingsPath).status).toBe('MISSING');
  });

  it('reports an unparsable settings file as CORRUPT', () => {
    const settingsPath = writeTempSettings('{ this is not json');
    expect(readSettings(settingsPath).status).toBe('CORRUPT');
  });

  it('reports a settings file that holds a JSON array as CORRUPT', () => {
    const settingsPath = writeTempSettings('[]');
    expect(readSettings(settingsPath).status).toBe('CORRUPT');
  });
});

describe('reconciling the local settings with the baseline', () => {
  it('writes a missing required setting', () => {
    const settingsPath = writeTempSettings({
      'chat.tools.terminal.autoApprove': { 'npm install': true },
    });
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).toContain(
      '"chat.subagents.allowInvocationsFromSubagents": true',
    );
  });

  it('corrects a mismatched required value', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).toContain(
      '"chat.subagents.allowInvocationsFromSubagents": true',
    );
  });

  it('preserves the unrelated local settings', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': true,
      'ollama-copilot.maxTokens': 500,
    });
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).toContain(
      '"ollama-copilot.maxTokens": 500',
    );
  });

  it('never adds the guarded setting to the local settings', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': true,
    });
    validateSettings({
      baseline: GUARDED_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).not.toContain(
      'python.terminal.useEnvFile',
    );
  });

  it('never rewrites the guarded setting that re-enables the ambient .env', () => {
    const settingsPath = writeTempSettings({
      'python.terminal.useEnvFile': true,
    });
    validateSettings({
      baseline: GUARDED_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).toContain(
      '"python.terminal.useEnvFile": true',
    );
  });

  it('changes no byte on a second apply', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    const bytes = readFileSync(settingsPath, 'utf8');
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(settingsPath, 'utf8')).toBe(bytes);
  });

  it('quarantines a corrupt settings file instead of destroying it', () => {
    const settingsPath = writeTempSettings('{ this is not json');
    const report = validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(report.quarantined).toHaveLength(1);
  });

  it('creates a missing settings file in apply mode', () => {
    const settingsPath = path.join(makeTempDir(), 'settings.json');
    const report = validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(report.state).toBe('CREATED');
  });

  it('reports an updated settings file in apply mode', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    const report = validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(report.state).toBe('UPDATED');
  });

  it('keeps the original corrupt bytes in the quarantine file', () => {
    const settingsPath = writeTempSettings('{ this is not json');
    const report = validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'apply',
    });
    expect(readFileSync(report.quarantined[0], 'utf8')).toBe('{ this is not json');
  });

  it('writes nothing in check mode', () => {
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    const bytes = readFileSync(settingsPath, 'utf8');
    validateSettings({
      baseline: REQUIRED_ONLY_BASELINE,
      settingsPath,
      mode: 'check',
    });
    expect(readFileSync(settingsPath, 'utf8')).toBe(bytes);
  });

  it('keeps the guarded setting out of the reconciled settings', () => {
    const reconciliation = reconcileSettings(GUARDED_BASELINE, {
      'chat.subagents.allowInvocationsFromSubagents': false,
    });
    expect(
      Object.prototype.hasOwnProperty.call(
        reconciliation.settings,
        'python.terminal.useEnvFile',
      ),
    ).toBe(false);
  });
});

describe('the validator command line', () => {
  it('exits 0 when the local settings match the baseline', () => {
    jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': true,
    });
    const code = main([
      '--json',
      '--check',
      '--settings-path',
      settingsPath,
      '--baseline',
      TRACKED_BASELINE_PATH,
    ]);
    expect(code).toBe(0);
  });

  it('exits 1 when the ambient .env is reactivated', () => {
    jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
    const settingsPath = writeTempSettings({
      'python.terminal.useEnvFile': true,
    });
    const code = main([
      '--json',
      '--check',
      '--settings-path',
      settingsPath,
      '--baseline',
      TRACKED_BASELINE_PATH,
    ]);
    expect(code).toBe(1);
  });

  it('exits 1 when a required setting drifts', () => {
    jest.spyOn(process.stdout, 'write').mockImplementation(() => true);
    const settingsPath = writeTempSettings({});
    const code = main([
      '--json',
      '--check',
      '--settings-path',
      settingsPath,
      '--baseline',
      TRACKED_BASELINE_PATH,
    ]);
    expect(code).toBe(1);
  });

  it('exits 2 on an unknown flag', () => {
    jest.spyOn(process.stderr, 'write').mockImplementation(() => true);
    expect(main(['--chek'])).toBe(EXIT_UNKNOWN_FLAG);
  });

  it('exits 2 when the check and the apply flags conflict', () => {
    jest.spyOn(process.stderr, 'write').mockImplementation(() => true);
    expect(main(['--check', '--apply'])).toBe(EXIT_UNKNOWN_FLAG);
  });

  it('changes nothing when an unknown flag is refused', () => {
    jest.spyOn(process.stderr, 'write').mockImplementation(() => true);
    const settingsPath = writeTempSettings({
      'chat.subagents.allowInvocationsFromSubagents': true,
    });
    const bytes = readFileSync(settingsPath, 'utf8');
    main(['--aply', '--apply', '--settings-path', settingsPath]);
    expect(readFileSync(settingsPath, 'utf8')).toBe(bytes);
  });
});

/**
 * THE REAL LOCAL SETTINGS FILE: the git-ignored, operator-owned
 * `.vscode/settings.json` of THIS machine.
 *
 * This block ONLY READS that file: it never writes, quarantines or applies to
 * it, so a test run can never damage the operator's local profile. It is the
 * focused real-settings check of slice TR-S3-settings: it locks down that the
 * ambient `.env` stays disabled in the terminal, so the next terminal restart
 * cannot re-import the `TURSO_*` variables that break libsql on Windows.
 *
 * The file is ABSENT on a fresh clone and on CI. Every assertion below
 * handles that case EXPLICITLY — it is never a silent skip.
 */
describe('the real local VS Code settings file', () => {
  it('is absent or a parsable settings object', () => {
    const settings = readSettings(REAL_SETTINGS_PATH);
    if (settings.status === 'MISSING') {
      // A machine WITHOUT a local settings file has NO local override at all:
      // the tracked baseline stays the reviewable contract.
      expect(settings.value).toBeNull();
      return;
    }
    expect(settings.status).toBe('OK');
    expect(typeof settings.value).toBe('object');
  });

  it('never re-enables the ambient .env in the terminal', () => {
    const settings = readSettings(REAL_SETTINGS_PATH);
    if (settings.status === 'MISSING') {
      expect(settings.value).toBeNull();
      return;
    }
    expect(settings.status).toBe('OK');
    // The guarded key is operator-owned: it may stay ABSENT (the editor
    // default applies) or hold the SAFE value, but it must NEVER hold the
    // forbidden value that re-enables the ambient `.env`.
    expect([undefined, false]).toContain(settings.value['python.terminal.useEnvFile']);
  });

  it('satisfies the tracked baseline contract', () => {
    const baseline = loadBaseline(TRACKED_BASELINE_PATH);
    expect(baseline.ok).toBe(true);
    const settings = readSettings(REAL_SETTINGS_PATH);
    if (settings.status === 'MISSING') {
      expect(settings.value).toBeNull();
      return;
    }
    expect(settings.status).toBe('OK');
    const comparison = compareSettings(baseline.baseline, settings.value);
    expect(comparison.drift).toEqual([]);
    expect(comparison.guarded).toEqual([]);
  });

  it('keeps the unrelated local values instead of a contract-only rewrite', () => {
    const settings = readSettings(REAL_SETTINGS_PATH);
    if (settings.status === 'MISSING') {
      expect(settings.value).toBeNull();
      return;
    }
    expect(settings.status).toBe('OK');
    const baseline = loadBaseline(TRACKED_BASELINE_PATH).baseline;
    const contractKeys = new Set([
      ...Object.keys(baseline?.required ?? {}),
      ...Object.keys(baseline?.guarded ?? {}),
    ]);
    const unrelated = Object.keys(settings.value).filter((key) => !contractKeys.has(key));
    // The patch changed ONE value: the operator's own settings are still here.
    expect(unrelated.length).toBeGreaterThan(0);
  });
});
