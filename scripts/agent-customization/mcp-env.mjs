/**
 * @module mcp-env
 * @description SHARED sanitized-environment builder for NeatapticTS MCP child
 * processes.
 *
 * WHY THIS MODULE EXISTS
 *
 * Every MCP surface that spawns a child process must hand that child a
 * sanitized environment, and the filter has to behave IDENTICALLY on every
 * surface. A per-surface copy is a liability: a new spawn site that forgets
 * the filter leaks the whole ambient family, and two copies that drift apart
 * disagree about what "sanitized" means. This module is the ONE
 * implementation; the spawn surfaces import it and re-export it.
 *
 * WHAT IS DROPPED
 *
 * A `TURSO_*` variable names a Turso/libSQL database TARGET. When a child
 * inherits one, it can open the LOCAL semantic index against a REMOTE sync
 * target, and the native libSQL driver then dies with a Windows path error
 * (OS error 123) before the child prints anything. The parent reports the
 * opaque "did not return valid JSON" instead of the real cause, so the
 * variable family is removed from the child environment rather than
 * explained.
 *
 * WHAT IS KEPT
 *
 * Everything else in the ambient environment — PATH, HOME, SystemRoot,
 * PATHEXT, COMSPEC, TEMP and every NODE_* variable a child may need — is
 * copied VERBATIM. Only the `TURSO_*` family and `undefined` values are
 * removed.
 */

/**
 * Prefix of the environment variables that must never reach a spawned child.
 *
 * Windows environment names are case-insensitive, so the comparison is made
 * against the UPPERCASED key: `TURSO_DATABASE_URL`, `turso_auth_token` and
 * `Turso_Sync_Url` all belong to the same family.
 */
const TURSO_ENV_PREFIX = 'TURSO_';

/**
 * Build the environment handed to a spawned child process.
 *
 * The child keeps the WHOLE ambient environment — PATH, HOME, and every
 * other variable a child may need — except the `TURSO_*` family, which is
 * dropped whatever its case (`TURSO_DATABASE_URL`, `turso_token`,
 * `Turso_Sync_Url`, …). Entries whose value is `undefined` are skipped as
 * well, because `spawnSync` would otherwise serialise them as the literal
 * string `"undefined"`.
 *
 * @param {Record<string, string | undefined>} [sourceEnv] - Environment to
 *   sanitize; defaults to the current `process.env`.
 * @returns {Record<string, string>} A copy of `sourceEnv` without any
 *   `TURSO_*` entry and without any `undefined` value.
 * @example
 * ```js
 * buildSanitizedEnv({ PATH: '/usr/bin', TURSO_DATABASE_URL: 'libsql://db' });
 * // → { PATH: '/usr/bin' }
 * ```
 */
export function buildSanitizedEnv(sourceEnv = process.env) {
  return Object.fromEntries(
    Object.entries(sourceEnv).filter(
      ([key, value]) =>
        value !== undefined &&
        !key.toUpperCase().startsWith(TURSO_ENV_PREFIX),
    ),
  );
}
