/**
 * @module cortex-db
 * @description Shared SQLite access helpers for the Repo Cortex MCP tools.
 *
 * Centralizes database path resolution, safe read-only connection opening,
 * result-row normalization, and input sanitization utilities used by every
 * corpus tool in `scripts/mcp-semantic/tools/`.
 */
import { createClient } from '@libsql/client';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import {
  defaultDatabasePath,
  repoRoot,
} from '../../../rag-index/init-schema.mjs';
import { requireString } from '../../agent-customization/mcp/mcp-utils.mjs';
import { sanitizeFtsQuery as sanitizeFtsQueryImpl } from '../../../rag-index/tokenizer.mjs';

/** Human-readable hint for operators when the semantic index database is missing. */
export const CORTEX_FIX_HINT = 'Run: node rag-index/build-index.mjs';

/**
 * Default embedded-replica sync interval in seconds.
 *
 * Tuned for RAG workloads where the corpus changes infrequently and a
 * one-minute lag is acceptable (Phase 1 verified the unit is seconds).
 */
const DEFAULT_SYNC_INTERVAL_SECONDS = 60;

/**
 * URL schemes that `@libsql/client` accepts verbatim.
 *
 * A database string that carries one of these schemes is a URL, not a
 * filesystem path: it must never be passed through `path.resolve` (which
 * would mangle the scheme) nor through `pathToFileURL` (which would encode
 * it a second time).
 */
const DATABASE_URL_SCHEME_PATTERN = /^(libsql|wss|ws|https|http|file):/i;

/**
 * Prefix of a `file:` URL, compared case-insensitively.
 *
 * A `file:` URL carries a LOCAL filesystem path, so — unlike the remote
 * schemes carried by {@link DATABASE_URL_SCHEME_PATTERN} — it may have to be
 * re-anchored to the repository root.
 */
const FILE_URL_SCHEME_PREFIX = 'file:';

/**
 * Prefix of the `file://` authority form, compared case-insensitively.
 *
 * `file://host/path` and `file:///C:/path` already carry their own absolute
 * prefix, so they are never re-anchored to the repository root.
 */
const FILE_URL_AUTHORITY_PREFIX = 'file://';

/**
 * Absolute Windows drive path, e.g. `C:\dir\file.sqlite`.
 *
 * A drive letter is not a URL scheme, so a `file:` URL whose local path
 * starts with one is already absolute.
 */
const WINDOWS_ABSOLUTE_PATH_PATTERN = /^[A-Za-z]:[\\/]/;

/**
 * Marker that selects the in-memory SQLite database.
 */
const MEMORY_DATABASE_MARKER = ':memory:';

/**
 * Separator placed between the components of a client-cache key.
 *
 * The unit separator (U+0000) cannot occur in a database path or a URL, so
 * it keeps the components unambiguous when a key is parsed back into the
 * target and the sync configuration it encodes.
 */
const CACHE_KEY_SEPARATOR = '\u0000';

/**
 * Sync configuration of a client that runs WITHOUT an embedded replica.
 *
 * An empty `syncUrl` means "no replica"; the interval is the compiled-in
 * default and is carried in the key only so that every key has the same
 * shape.
 */
const NO_SYNC_CONFIG = Object.freeze({
  syncUrl: '',
  syncIntervalSeconds: DEFAULT_SYNC_INTERVAL_SECONDS,
});

/**
 * Cache of `@libsql/client` `Client` instances keyed by the database TARGET
 * and the EFFECTIVE SYNC CONFIGURATION.
 *
 * Each unique combination gets a single cached client so repeated calls to
 * {@link getTursoClient} reuse the same connection rather than opening a
 * new one on every invocation. Keying on the configuration as well as the
 * target keeps two calls that resolve to the SAME database but ask for
 * DIFFERENT replica settings from sharing one entry — otherwise whichever
 * call populated the cache first would silently fix the configuration for
 * both.
 */
const tursoClientCache = new Map();

/**
 * Resolve the corpus database URL from an explicit override, the
 * `TURSO_DATABASE_URL` environment variable, or the compiled-in default path.
 *
 * **Precedence, highest first:**
 *
 * 1. An EXPLICIT `databasePath` argument always wins over the ambient
 *    `TURSO_DATABASE_URL` for the DATABASE TARGET. The caller's intent is
 *    never shadowed by the environment. The precedence is scoped to the
 *    TARGET: the other ambient variables are not target selectors — the
 *    ambient `TURSO_AUTH_TOKEN` is still attached to an explicit-path client
 *    (see {@link getTursoClient}), while the ambient `TURSO_SYNC_URL` /
 *    `TURSO_SYNC_INTERVAL` never are.
 * 2. Only when NO explicit path is given is the ambient `TURSO_DATABASE_URL`
 *    consulted.
 * 3. With neither an explicit path nor an ambient Turso URL, the compiled-in
 *    `defaultDatabasePath` is used; it is already absolute.
 *
 * An EMPTY string counts as ABSENT: `''` is treated exactly like `undefined`,
 * so it selects the ambient configuration rather than naming a target.
 *
 * **Target resolution** (applied to whichever value wins the precedence
 * above):
 *
 * - `':memory:'` is returned VERBATIM.
 * - A `file:` URL whose local path is ALREADY ABSOLUTE is returned VERBATIM —
 *   `file::memory:`, `file:/abs/path`, `file:C:\abs\path` and
 *   `file:///C:/abs/path` all survive untouched.
 * - A `file:` URL whose local path is RELATIVE is anchored to the REPOSITORY
 *   ROOT and returned as an absolute `file:` URL. A configuration string such
 *   as `file:./rag-index/data/turso-replica.sqlite` therefore opens the
 *   repository-anchored replica independently of the launch working
 *   directory.
 * - Any other URL scheme (`libsql:`, `wss:`, `ws:`, `https:`, `http:`) is
 *   returned VERBATIM — the documented cloud URL `libsql://my-db.turso.io`
 *   stays available.
 * - A plain filesystem path is resolved against the REPOSITORY ROOT
 *   (`repoRoot`), never against the launch working directory: an absolute
 *   input is returned unchanged, and a relative input is anchored to the
 *   repository. Repository-relativity is a property of this RESOLVER, not of
 *   the caller's current directory.
 *
 * The resolution is IDEMPOTENT: resolving an already-resolved value returns
 * it unchanged, so a caller may pass either the raw value or the resolved
 * one.
 *
 * @param {string | undefined} databasePath - Explicit database path or URL
 *   override supplied by the caller. An empty string counts as absent.
 * @returns {string} Database URL, the `':memory:'` marker, or an absolute
 *   resolved database path.
 * @example
 * ```js
 * resolveDatabasePath('rag-index/data/turso-replica.sqlite');
 * // → '<repoRoot>/rag-index/data/turso-replica.sqlite' (independent of CWD)
 * resolveDatabasePath('file:./rag-index/data/turso-replica.sqlite');
 * // → 'file:///<repoRoot>/rag-index/data/turso-replica.sqlite' (independent of CWD)
 * ```
 */
export function resolveDatabasePath(databasePath) {
  const hasExplicitPath =
    typeof databasePath === 'string' && databasePath !== '';

  if (hasExplicitPath) return resolveDatabaseTarget(databasePath);

  const tursoUrl = process.env.TURSO_DATABASE_URL;
  if (tursoUrl) return resolveDatabaseTarget(tursoUrl);

  return path.resolve(defaultDatabasePath);
}

/**
 * Get an async `@libsql/client` `Client` for the corpus database.
 *
 * This is the sole database entry point for all Repo Cortex MCP tools. It
 * creates (or reuses a cached) `Client` instance configured from
 * environment variables and/or an explicit database path override.
 *
 * **Resolution:** the database TARGET is resolved by
 * {@link resolveDatabasePath}, so an explicit `databasePath` wins over the
 * ambient `TURSO_DATABASE_URL`, a relative path is anchored to the repository
 * root instead of the launch working directory, and a RELATIVE `file:` URL
 * (for example `file:./rag-index/data/turso-replica.sqlite`) is anchored to
 * the repository-anchored replica as well. An EMPTY string counts as absent:
 * `''` is treated exactly like `undefined`.
 *
 * **Ambient configuration that survives an explicit path:** the precedence
 * above is scoped to the DATABASE TARGET. The ambient `TURSO_AUTH_TOKEN` is
 * still attached to an explicit-path client, because it is the credential
 * for the resolved database rather than a target selector. The ambient
 * `TURSO_SYNC_URL` / `TURSO_SYNC_INTERVAL` are NOT attached to an
 * explicit-path client.
 *
 * **Connection caching:** a client is cached per RESOLVED TARGET plus
 * EFFECTIVE SYNC CONFIGURATION, so two calls that resolve to the same
 * database but request different replica settings get separate clients and
 * neither silently inherits the other's configuration.
 *
 * **Embedded replica support:** the client is configured as an embedded
 * replica — a local `file:` database that syncs from a remote Turso instance
 * — ONLY when a sync URL is available. The EFFECTIVE sync configuration
 * depends on the CALL FORM:
 *
 * - With an EXPLICIT `databasePath` the configuration comes from `options`
 *   ONLY (`options.syncUrl`, `options.syncInterval`); the ambient
 *   `TURSO_SYNC_URL` / `TURSO_SYNC_INTERVAL` are never consulted. An
 *   explicit path never inherits the ambient sync URL: the native
 *   embedded-replica branch requires a `file:` primary and dies with a
 *   Windows `OS error 123` when a local file is combined with a remote sync
 *   target.
 * - WITHOUT an explicit `databasePath` the configuration comes from the
 *   ambient `TURSO_SYNC_URL` / `TURSO_SYNC_INTERVAL`, and `options` wins
 *   whenever it names a value.
 *
 * The `TURSO_SYNC_INTERVAL` env var controls the sync interval in
 * **seconds** (Phase 1 verified the unit is seconds, not milliseconds).
 * Read-your-writes is enabled by default.
 *
 * **Environment variables:**
 * - `TURSO_DATABASE_URL` — primary URL, used by {@link resolveDatabasePath}
 *   only when NO explicit path is given
 * - `TURSO_AUTH_TOKEN` — JWT auth token for cloud access (optional); it is
 *   attached to every client, including an explicit-path one
 * - `TURSO_SYNC_URL` — sync URL for embedded replica (optional, and only
 *   honored when no explicit path was given)
 * - `TURSO_SYNC_INTERVAL` — sync interval in seconds (optional, default 60)
 *
 * @param {string | undefined} [databasePath] - Explicit database URL or path
 *   override. When omitted (or empty), {@link resolveDatabasePath}
 *   determines the URL from the ambient `TURSO_DATABASE_URL` or the
 *   compiled-in default.
 * @param {object} [options] - Optional client configuration overrides.
 * @param {string} [options.syncUrl] - Explicit embedded-replica sync URL.
 *   With an explicit `databasePath` this is the ONLY source of a sync URL;
 *   without one the ambient `TURSO_SYNC_URL` is used when this is absent.
 * @param {number | string} [options.syncInterval] - Explicit embedded-replica
 *   sync interval in seconds.
 * @returns {Promise<import('@libsql/client').Client>} Cached or newly created
 *   async libSQL client.
 */
export async function getTursoClient(databasePath, options = {}) {
  // Step 1: resolve the target and the effective sync configuration of THIS
  // call form, then encode both into a single cache key.
  const target = resolveDatabasePath(databasePath);
  const syncConfig = resolveEffectiveSyncConfig(databasePath, options);
  const cacheKey = buildCacheKey(target, syncConfig);

  const cachedClient = tursoClientCache.get(cacheKey);
  if (cachedClient) return cachedClient;

  // Step 2: derive the client configuration FROM THE KEY, so the cached entry
  // and the created client can never describe different resolved states.
  const resolved = parseCacheKey(cacheKey);

  // Convert plain filesystem paths to file: URLs for @libsql/client.
  // Only known URL schemes (libsql:, file:, http:, https:, ws:, wss:, :memory:) are passed as-is.
  // Windows drive letters (C:) look like schemes but are not valid URL schemes.
  const isUrl =
    DATABASE_URL_SCHEME_PATTERN.test(resolved.target) ||
    resolved.target === MEMORY_DATABASE_MARKER;
  const resolvedUrl = isUrl
    ? resolved.target
    : pathToFileURL(resolved.target).href;

  const clientConfig = { url: resolvedUrl, timeout: 5000 };

  const authToken = process.env.TURSO_AUTH_TOKEN;
  if (authToken) clientConfig.authToken = authToken;

  // Step 3: attach the replica settings together, so a plain local client
  // never carries a stray sync target.
  if (resolved.syncUrl) {
    clientConfig.syncUrl = resolved.syncUrl;
    clientConfig.syncInterval = resolved.syncIntervalSeconds;
  }

  const client = createClient(clientConfig);
  tursoClientCache.set(cacheKey, client);
  return client;
}

/**
 * Close and evict the cached `@libsql/client` `Client`(s) of a database
 * target.
 *
 * Useful for tests and short-lived CLI scripts that need to release file
 * handles before deleting temp directories. In the long-lived MCP server
 * process, clients are cached for the process lifetime and never closed.
 *
 * The cache is keyed by the RESOLVED database target (see
 * {@link resolveDatabasePath}) plus the effective sync configuration, so this
 * evicts EVERY cached client of that target — whatever configuration it was
 * opened with — and the caller may pass the same raw path it used to open
 * the client.
 *
 * @param {string | undefined} [databasePath] - Database path or URL that was
 *   passed to {@link getTursoClient}. Every cached client of the resolved
 *   target is closed.
 * @returns {Promise<void>}
 */
export async function closeTursoClient(databasePath) {
  const target = resolveDatabasePath(databasePath);
  const matchingEntries = [...tursoClientCache.entries()].filter(
    ([cacheKey]) => parseCacheKey(cacheKey).target === target,
  );

  for (const [, client] of matchingEntries) {
    await client.close();
  }

  for (const [cacheKey] of matchingEntries) {
    tursoClientCache.delete(cacheKey);
  }
}

/**
 * Return the number of cached libSQL clients.
 *
 * Used by diagnostics and benchmarks to verify that connection pooling is
 * working (a healthy long-lived process should have one client per database
 * TARGET and effective sync configuration rather than a new client per
 * query).
 *
 * @returns {number} Size of the internal client cache.
 */
export function getCachedClientCount() {
  return tursoClientCache.size;
}

/**
 * Insert or replace a cached libSQL client for a specific database URL.
 *
 * Primarily intended for tests that need to inject an in-memory or
 * pre-configured client so tools do not open new file-backed connections.
 * The caller is responsible for closing any previously cached client and for
 * clearing the entry when the test finishes.
 *
 * **Cache key:** the entry is keyed by the RESOLVED database target (see
 * {@link resolveDatabasePath}) with NO sync configuration — the explicit form
 * {@link getTursoClient} uses when it is called with the same raw path and no
 * options — so an injected client is found by a later {@link getTursoClient}
 * call that passes the same raw path, and the resolution is idempotent, so
 * the already-resolved value works too.
 *
 * @param {string} url - Database URL or path key to cache the client under.
 * @param {import('@libsql/client').Client | undefined} client - Client to cache, or `undefined` to evict.
 * @returns {void}
 */
export function setTursoClient(url, client) {
  requireString(url, 'url');
  const cacheKey = buildCacheKey(resolveDatabasePath(url), NO_SYNC_CONFIG);
  if (client === undefined) {
    tursoClientCache.delete(cacheKey);
  } else {
    tursoClientCache.set(cacheKey, client);
  }
}

/**
 * Read a single chunk by ID using an async `@libsql/client` `Client`.
 *
 * This is the Turso/libSQL replacement for the synchronous
 * `db.prepare(sql).get()` + {@link readChunkRow} pattern used by the MCP
 * load-chunk tool. It queries the `chunks` table joined with `documents`
 * and returns a normalized chunk descriptor via {@link readChunkRow}.
 *
 * @param {import('@libsql/client').Client} client - Async libSQL client
 *   (obtained from {@link getTursoClient}).
 * @param {number} chunkId - Numeric chunk ID to read.
 * @returns {Promise<ReturnType<typeof readChunkRow>>} Normalized chunk
 *   descriptor.
 * @throws {Error} When the chunk ID does not exist in the database.
 */
export async function readChunk(client, chunkId) {
  const result = await client.execute({
    sql: `
      SELECT d.file_path, d.doc_family, c.doc_id, c.chunk_id, c.chunk_index,
        c.heading_path, c.body_text, c.char_start, c.char_end,
        c.parent_chunk_id, c.depth, c.context_header,
        c.symbol_name, c.signature_text, c.jsdoc_text, c.export_type,
        c.module_path, c.arch_layer, c.jsdoc_quality, c.jsdoc_word_count,
        c.cyclomatic_complexity, c.test_coverage, c.source_path_pattern,
        c.slice_id, c.step_number, c.phase, c.status
      FROM chunks c
      JOIN documents d ON d.doc_id = c.doc_id
      WHERE c.chunk_id = ?
    `,
    args: [chunkId],
  });

  const row = result.rows[0];
  if (!row) throw new Error(`Chunk not found: ${chunkId}`);

  return readChunkRow(row);
}

/**
 * Clamp and coerce a raw result-limit value to an integer in [1, 50].
 *
 * @param {unknown} value - Raw limit value from the tool input.
 * @param {number} [fallback=10] - Default when `value` is absent or not a finite number.
 * @returns {number} Clamped integer limit.
 */
export function normalizeLimit(value, fallback = 10) {
  const numericLimit = Number(value ?? fallback);
  if (!Number.isFinite(numericLimit)) return fallback;
  return Math.min(Math.max(Math.trunc(numericLimit), 1), 50);
}

/**
 * Normalize and validate a file path so it stays inside the repository root.
 *
 * **Security:** Rejects any path that resolves outside `repoRoot` (i.e. the
 * relative result begins with `../` or is absolute). This prevents
 * path-traversal attacks where a malicious caller could request files outside
 * the repository (e.g. `../../etc/passwd` or an absolute system path such as
 * `/etc/shadow`).
 *
 * Absolute paths that resolve inside `repoRoot` are accepted and converted to
 * POSIX repo-relative paths, which is required on Windows where callers may
 * pass the absolute repository root (e.g. `C:\NeatapticTS`).
 *
 * @param {string} filePath - Caller-supplied file path.
 * @returns {string} POSIX-normalized repo-relative path (`'.'` for the repo root).
 * @throws {Error} When the path escapes the repository root.
 */
export function normalizeRepoPath(filePath) {
  const requestedPath = requireString(filePath, 'file_path');
  const absoluteRequested = path.resolve(repoRoot, requestedPath);
  const relativeToRepo = path
    .relative(repoRoot, absoluteRequested)
    .replaceAll('\\', '/');
  if (relativeToRepo.startsWith('../') || path.isAbsolute(relativeToRepo)) {
    throw new Error('file_path must stay inside the repository.');
  }

  return relativeToRepo === '' ? '.' : relativeToRepo;
}

/**
 * Convert a validated repo-relative path to an absolute filesystem path.
 *
 * Always validates via {@link normalizeRepoPath} before joining with the
 * repository root, so path-traversal is rejected before any filesystem access.
 *
 * @param {string} filePath - Repo-relative file path.
 * @returns {string} Absolute filesystem path.
 * @throws {Error} When `filePath` escapes the repository root.
 */
export function toAbsoluteRepoPath(filePath) {
  return path.join(repoRoot, normalizeRepoPath(filePath));
}

/**
 * Convert a numeric Unix-millisecond timestamp to an ISO 8601 string.
 *
 * @param {unknown} value - Raw timestamp value (e.g. from a SQLite integer column).
 * @returns {string | null} ISO 8601 string, or `null` when the value is missing or non-numeric.
 */
export function asIsoTimestamp(value) {
  const numericValue = Number(value);
  return Number.isFinite(numericValue) && numericValue > 0
    ? new Date(numericValue).toISOString()
    : null;
}

/**
 * Sanitizes user-supplied text for safe use as an FTS5 MATCH query.
 *
 * Delegates to {@link sanitizeFtsQueryImpl} in `rag-index/tokenizer.mjs`,
 * which preserves code identifiers (dotted, camelCase, snake_case, file-extension
 * hints) as quoted phrases and applies prefix wildcards to plain words.
 *
 * @param {string} raw - User-supplied or agent-supplied query string.
 * @returns {string} FTS5-safe query string, or empty string if no terms remain.
 */
export function sanitizeFtsQuery(raw) {
  return sanitizeFtsQueryImpl(raw);
}

/**
 * Normalize a raw SQLite chunk row into a typed chunk descriptor.
 *
 * Includes v2 semantic chunking columns (depth, parent_chunk_id,
 * context_header, symbol_name, signature_text, jsdoc_text, export_type, module_path),
 * v3 metadata enrichment columns (arch_layer, jsdoc_quality, jsdoc_word_count,
 * cyclomatic_complexity, test_coverage, source_path_pattern), and the A1
 * step-packet slice metadata columns (slice_id, step_number, phase, status).
 *
 * @param {Record<string, unknown>} row - Raw row from `chunks` joined with `documents`.
 * @returns {{ chunk_id: number, file_path: string, family: string, chunk_index: number, heading_path: string | null, text: string, char_start: number, char_end: number, depth: number, parent_chunk_id: number | null, context_header: string | null, symbol_name: string | null, signature_text: string | null, jsdoc_text: string | null, export_type: string | null, module_path: string | null, arch_layer: string | null, jsdoc_quality: string | null, jsdoc_word_count: number | null, cyclomatic_complexity: number | null, test_coverage: string | null, source_path_pattern: string | null, slice_id: string | null, step_number: number | null, phase: string | null, status: string | null }} Normalized chunk descriptor with v3 and A1 metadata.
 */
export function readChunkRow(row) {
  return {
    arch_layer: row.arch_layer ?? null,
    char_end: Number(row.char_end),
    char_start: Number(row.char_start),
    chunk_id: Number(row.chunk_id),
    chunk_index: Number(row.chunk_index),
    context_header: row.context_header ?? null,
    cyclomatic_complexity:
      row.cyclomatic_complexity != null
        ? Number(row.cyclomatic_complexity)
        : null,
    depth: Number(row.depth ?? 0),
    export_type: row.export_type ?? null,
    family: row.doc_family,
    file_path: row.file_path,
    heading_path: row.heading_path ?? null,
    jsdoc_quality: row.jsdoc_quality ?? null,
    jsdoc_text: row.jsdoc_text ?? null,
    jsdoc_word_count:
      row.jsdoc_word_count != null ? Number(row.jsdoc_word_count) : null,
    module_path: row.module_path ?? null,
    parent_chunk_id:
      row.parent_chunk_id != null ? Number(row.parent_chunk_id) : null,
    phase: row.phase ?? null,
    signature_text: row.signature_text ?? null,
    slice_id: row.slice_id ?? null,
    source_path_pattern: row.source_path_pattern ?? null,
    status: row.status ?? null,
    step_number: row.step_number != null ? Number(row.step_number) : null,
    symbol_name: row.symbol_name ?? null,
    test_coverage: row.test_coverage ?? null,
    text: row.body_text,
  };
}

/**
 * Resolve the EFFECTIVE embedded-replica configuration of a call.
 *
 * The configuration depends on the CALL FORM, never on the resolved target:
 *
 * - With an EXPLICIT `databasePath` the configuration comes from `options`
 *   ONLY. The ambient `TURSO_SYNC_URL` / `TURSO_SYNC_INTERVAL` are never
 *   consulted, so an explicit-path caller never inherits the environment's
 *   replica settings.
 * - WITHOUT an explicit `databasePath` the configuration comes from the
 *   ambient `TURSO_SYNC_URL` / `TURSO_SYNC_INTERVAL`, and `options` wins
 *   whenever it names a value.
 *
 * An EMPTY string counts as absent in every position: an empty
 * `databasePath` is no explicit path, and an empty sync URL means "no
 * embedded replica".
 *
 * @param {string | undefined} databasePath - Raw database path/URL argument.
 * @param {{ syncUrl?: string, syncInterval?: number | string }} options -
 *   Per-call client configuration overrides.
 * @returns {{ syncUrl: string, syncIntervalSeconds: number }} The effective
 *   sync configuration of the call.
 */
function resolveEffectiveSyncConfig(databasePath, options) {
  const hasExplicitPath =
    typeof databasePath === 'string' && databasePath !== '';

  if (hasExplicitPath) {
    return {
      syncUrl: options.syncUrl ?? '',
      syncIntervalSeconds: resolveSyncIntervalSeconds(options.syncInterval),
    };
  }

  return {
    syncUrl: options.syncUrl ?? process.env.TURSO_SYNC_URL ?? '',
    syncIntervalSeconds: resolveSyncIntervalSeconds(
      options.syncInterval ?? process.env.TURSO_SYNC_INTERVAL,
    ),
  };
}

/**
 * Build the cache key that identifies ONE client configuration.
 *
 * The key encodes the RESOLVED database target AND the effective sync
 * configuration, so two calls that resolve to the same target but request
 * different replica settings get different cache entries — and neither can
 * silently inherit the other's configuration.
 *
 * @param {string} target - Resolved database target.
 * @param {{ syncUrl: string, syncIntervalSeconds: number }} syncConfig -
 *   Effective sync configuration of the call.
 * @returns {string} The cache key.
 */
function buildCacheKey(target, syncConfig) {
  return [
    target,
    syncConfig.syncUrl,
    String(syncConfig.syncIntervalSeconds),
  ].join(CACHE_KEY_SEPARATOR);
}

/**
 * Parse a cache key back into the target and sync configuration it encodes.
 *
 * Parsing the key — instead of re-reading the environment — guarantees that
 * the client configuration and the cache entry always describe the same
 * resolved state.
 *
 * @param {string} cacheKey - Key built by {@link buildCacheKey}.
 * @returns {{ target: string, syncUrl: string, syncIntervalSeconds: number }}
 *   The decoded target and sync configuration.
 */
function parseCacheKey(cacheKey) {
  const firstSeparator = cacheKey.indexOf(CACHE_KEY_SEPARATOR);
  const lastSeparator = cacheKey.lastIndexOf(CACHE_KEY_SEPARATOR);

  return {
    target: cacheKey.slice(0, firstSeparator),
    syncUrl: cacheKey.slice(firstSeparator + 1, lastSeparator),
    syncIntervalSeconds: Number(cacheKey.slice(lastSeparator + 1)),
  };
}

/**
 * Resolve a raw database target into the value the client layer and the
 * cache both key on.
 *
 * **Rules, applied in order:**
 *
 * 1. The in-memory marker `':memory:'` is returned VERBATIM.
 * 2. A value that carries no known URL scheme is a plain filesystem path and
 *    is resolved against the REPOSITORY ROOT, never against the launch
 *    working directory.
 * 3. A `file:` URL is resolved by {@link resolveFileUrlTarget}.
 * 4. Any other URL scheme (`libsql:`, `wss:`, `ws:`, `https:`, `http:`) is
 *    returned VERBATIM — the documented cloud URL
 *    `libsql://my-db.turso.io` must survive untouched.
 *
 * The derivation is idempotent: resolving an already-resolved value returns
 * it unchanged.
 *
 * @param {string} value - Raw database target (filesystem path or URL).
 * @returns {string} Resolved database target.
 */
function resolveDatabaseTarget(value) {
  if (value === MEMORY_DATABASE_MARKER) return value;
  if (!DATABASE_URL_SCHEME_PATTERN.test(value)) {
    return path.resolve(repoRoot, value);
  }
  if (!isFileUrl(value)) return value;
  return resolveFileUrlTarget(value);
}

/**
 * Resolve a `file:` URL to an absolute, repository-anchored URL.
 *
 * A `file:` URL whose local path is already absolute is returned VERBATIM;
 * a relative local path is anchored to the repository root and returned as
 * an absolute `file:` URL.
 *
 * @param {string} value - A `file:` URL.
 * @returns {string} The URL unchanged when it is already absolute, otherwise
 *   an absolute `file:` URL anchored to the repository root.
 */
function resolveFileUrlTarget(value) {
  if (hasFileUrlAuthority(value)) return value;

  const localPath = value.slice(FILE_URL_SCHEME_PREFIX.length);
  if (localPath === '' || localPath === MEMORY_DATABASE_MARKER) return value;
  if (isAbsoluteLocalPath(localPath)) return value;

  return pathToFileURL(path.resolve(repoRoot, localPath)).href;
}

/**
 * Report whether a value carries the `file:` URL scheme.
 *
 * @param {string} value - Raw database target.
 * @returns {boolean} `true` when the value starts with `file:`.
 */
function isFileUrl(value) {
  return (
    value.slice(0, FILE_URL_SCHEME_PREFIX.length).toLowerCase() ===
    FILE_URL_SCHEME_PREFIX
  );
}

/**
 * Report whether a `file:` URL already carries an authority/`///` prefix.
 *
 * @param {string} value - A `file:` URL.
 * @returns {boolean} `true` for the `file://…` form.
 */
function hasFileUrlAuthority(value) {
  return (
    value.slice(0, FILE_URL_AUTHORITY_PREFIX.length).toLowerCase() ===
    FILE_URL_AUTHORITY_PREFIX
  );
}

/**
 * Report whether a local filesystem path is already absolute.
 *
 * @param {string} localPath - Local path taken from a `file:` URL.
 * @returns {boolean} `true` for a Windows drive path or a `/`-rooted path.
 */
function isAbsoluteLocalPath(localPath) {
  return (
    WINDOWS_ABSOLUTE_PATH_PATTERN.test(localPath) ||
    localPath.startsWith('/')
  );
}

/**
 * Convert a raw embedded-replica sync-interval value into a number of
 * seconds.
 *
 * The `TURSO_SYNC_INTERVAL` environment variable and an explicit
 * `options.syncInterval` may both arrive as strings; the native client
 * expects a number. An absent, empty, or non-numeric value falls back to
 * {@link DEFAULT_SYNC_INTERVAL_SECONDS} instead of propagating `NaN` into the
 * native layer.
 *
 * @param {string | number | undefined} value - Raw interval value in seconds.
 * @returns {number} Sync interval in seconds.
 */
function resolveSyncIntervalSeconds(value) {
  if (value === undefined || value === null || value === '') {
    return DEFAULT_SYNC_INTERVAL_SECONDS;
  }

  const numericValue = Number(value);
  return Number.isFinite(numericValue)
    ? numericValue
    : DEFAULT_SYNC_INTERVAL_SECONDS;
}
