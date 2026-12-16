/**
 * @fileoverview RED contract for the SHARED sanitized-environment builder.
 *
 * Slice: TR-S4-env-red — Phase 2, Step 04 of `plans/completed/telemetry-repair.plans.md`.
 *
 * THIS FILE IS THE RED CONTRACT AND IT IS AUTHORED BEFORE ANY PRODUCTION
 * BYTE. The shared module `scripts/agent-customization/mcp-env.mjs` does not
 * exist on disk today, so every case below is RED today. The implementing
 * slices (`TR-S4-env-mcp`, `TR-S4-env-facade`, `TR-S4-env-helper`) turn these
 * cases GREEN WITHOUT EDITING A SINGLE LINE OF THIS FILE.
 *
 * THE FOUR NAMED CASES
 *   RED-1  the shared module exists and exports `buildSanitizedEnv`.
 *   RED-2  the gate RE-EXPORTS the shared builder as the SAME FUNCTION
 *          OBJECT — an identity assertion, never a behavioural copy.
 *   RED-3  a child spawned while `TURSO_DATABASE_URL` is set never receives
 *          that variable.
 *   RED-4  no `TURSO_*` entry survives whatever its case, and every other
 *          variable the child needs is kept.
 *
 * THE RED RUN IS RED BY ASSERTION, NEVER BY AN IMPORT FAILURE. The dynamic
 * import of the not-yet-existing shared module is wrapped so that a
 * module-resolution failure is CONVERTED INTO A NAMED ASSERTION FAILURE.
 * The focused run must report a failing assertion, never an uncaught
 * ERR_MODULE_NOT_FOUND error.
 *
 * The gate module is safe to import for its CURRENT export: its main guard
 * (`neataptic-gate-mcp.mjs:571`) only starts the server when the module is
 * the process entry point, so importing it from a test never boots a server.
 */

import { expect } from '@jest/globals';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';

const SHARED_MODULE_PATH = './mcp-env.mjs';
const GATE_MODULE_PATH = './mcp/neataptic-gate-mcp.mjs';

/**
 * Import the shared sanitized-environment module WITHOUT letting a
 * module-resolution failure escape as an uncaught error.
 *
 * @returns {Promise<{
 *   ok: boolean,
 *   exports: Record<string, unknown> | null,
 *   error: Error | null,
 * }>} The import outcome; `ok` is false when the module did not resolve.
 */
async function loadSharedModule() {
  try {
    const sharedExports = await import(SHARED_MODULE_PATH);
    return { ok: true, exports: sharedExports, error: null };
  } catch (error) {
    return { ok: false, exports: null, error };
  }
}

/**
 * Import the gate MCP module WITHOUT letting a module-resolution failure
 * escape as an uncaught error.
 *
 * @returns {Promise<{
 *   ok: boolean,
 *   exports: Record<string, unknown> | null,
 *   error: Error | null,
 * }>} The import outcome; `ok` is false when the module did not resolve.
 */
async function loadGateModule() {
  try {
    const gateExports = await import(GATE_MODULE_PATH);
    return { ok: true, exports: gateExports, error: null };
  } catch (error) {
    return { ok: false, exports: null, error };
  }
}

/**
 * Summarize the outcome of importing the shared module so that a
 * module-resolution failure is reported INSIDE an assertion diff instead of
 * escaping as an uncaught ERR_MODULE_NOT_FOUND error.
 *
 * @param {{ ok: boolean, exports: Record<string, unknown> | null, error: Error | null }} shared
 *   The outcome returned by {@link loadSharedModule}.
 * @returns {{
 *   resolved: boolean,
 *   exports: string[],
 *   resolutionError: string | null,
 * }} A plain, comparable summary of the import outcome.
 */
function summarizeSharedModule(shared) {
  return {
    resolved: shared.ok,
    exports: shared.ok ? Object.keys(shared.exports ?? {}).toSorted() : [],
    resolutionError: shared.ok
      ? null
      : String(shared.error?.message ?? shared.error),
  };
}

/**
 * Spawn a REAL child process that reports the environment it observed.
 *
 * @param {Record<string, string>} childEnv - Environment handed to the child.
 * @returns {Record<string, string>} The environment the child reported.
 */
function spawnEnvironmentReporter(childEnv) {
  const spawned = spawnSync(
    process.execPath,
    ['-e', 'process.stdout.write(JSON.stringify(process.env));'],
    { encoding: 'utf8', env: childEnv },
  );

  assert.equal(
    spawned.status,
    0,
    `environment reporter child failed (status ${String(spawned.status)}): ${spawned.stderr ?? ''}`,
  );

  return JSON.parse(spawned.stdout);
}

describe('scripts/agent-customization/mcp-env.mjs', () => {
  describe('buildSanitizedEnv', () => {
    it('RED-1 exposes the shared builder from the shared module', async () => {
      // Arrange
      const shared = await loadSharedModule();

      // Act + Assert — a module-resolution failure is reported as a NAMED
      // ASSERTION FAILURE (with the resolution error inside the diff), never
      // as an uncaught ERR_MODULE_NOT_FOUND error.
      expect(summarizeSharedModule(shared)).toMatchObject({
        resolved: true,
        exports: expect.arrayContaining(['buildSanitizedEnv']),
        resolutionError: null,
      });
    });

    it('RED-2 is re-exported by the gate as the same function object', async () => {
      // Arrange
      const gate = await loadGateModule();
      const shared = await loadSharedModule();

      // Act + Assert — the IDENTITY contract, not a behavioural copy: the
      // gate must hand back the very function object the shared module
      // exports.
      expect(gate.ok).toBe(true);
      expect(gate.exports.buildSanitizedEnv).toBe(
        shared.exports?.buildSanitizedEnv,
      );
    });

    it('RED-3 never hands TURSO_DATABASE_URL to a spawned child', async () => {
      // Arrange
      const shared = await loadSharedModule();
      expect(summarizeSharedModule(shared)).toMatchObject({
        resolved: true,
        exports: expect.arrayContaining(['buildSanitizedEnv']),
        resolutionError: null,
      });
      const buildSanitizedEnv = shared.exports.buildSanitizedEnv;
      const originalDatabaseUrl = process.env.TURSO_DATABASE_URL;
      process.env.TURSO_DATABASE_URL = 'libsql://ambient.turso.io';

      try {
        // Act
        const childEnv = spawnEnvironmentReporter(
          buildSanitizedEnv(process.env),
        );

        // Assert
        expect(childEnv.TURSO_DATABASE_URL).toBeUndefined();
      } finally {
        if (originalDatabaseUrl === undefined) {
          delete process.env.TURSO_DATABASE_URL;
        } else {
          process.env.TURSO_DATABASE_URL = originalDatabaseUrl;
        }
      }
    });

    it('RED-4 drops every TURSO_* entry whatever its case and keeps the rest', async () => {
      // Arrange
      const shared = await loadSharedModule();
      expect(summarizeSharedModule(shared)).toMatchObject({
        resolved: true,
        exports: expect.arrayContaining(['buildSanitizedEnv']),
        resolutionError: null,
      });
      const buildSanitizedEnv = shared.exports.buildSanitizedEnv;
      const sourceEnv = {
        ...process.env,
        TURSO_AUTH_TOKEN: 'token',
        turso_database_url: 'libsql://db.turso.io',
        Turso_Sync_Interval: '30',
        TURSO_SYNC_URL: 'libsql://sync.turso.io',
        NEATAPTIC_MODE: 'test',
        NEATAPTIC_RED_PROBE: 'kept',
      };

      // Act
      const childEnv = spawnEnvironmentReporter(buildSanitizedEnv(sourceEnv));
      const survivingTursoKeys = Object.keys(childEnv).filter((key) =>
        key.toUpperCase().startsWith('TURSO_'),
      );

      // Assert
      expect(survivingTursoKeys).toEqual([]);
      expect({
        NEATAPTIC_MODE: childEnv.NEATAPTIC_MODE,
        NEATAPTIC_RED_PROBE: childEnv.NEATAPTIC_RED_PROBE,
      }).toEqual({
        NEATAPTIC_MODE: 'test',
        NEATAPTIC_RED_PROBE: 'kept',
      });
    });
  });
});
