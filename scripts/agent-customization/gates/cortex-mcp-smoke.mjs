import { existsSync, statSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

import { invokeServerRequest, MCP_REPO_ROOT } from '../mcp/mcp-utils.mjs';
import {
  CORTEX_FIX_HINT,
  resolveDatabasePath,
} from '../../mcp-semantic/tools/cortex-db.mjs';
import { createRepoCortexMcpServer } from '../../mcp-semantic/repo-cortex-mcp.mjs';
import { defaultDatabasePath } from '../../../rag-index/init-schema.mjs';

const OWNER = '05-green-testing';

/**
 * Run the Repo Cortex MCP smoke gate against a semantic index.
 *
 * The target is the LOCAL repository index by default. The ambient
 * `TURSO_DATABASE_URL` must never decide WHICH index the gate reads: it can
 * point at a remote replica (which the native libSQL driver cannot open) or
 * at a URL that is not a local file, and the gate would then report
 * "Semantic index is missing or empty" for a fully populated index. An
 * explicit `databasePath` still wins over the default.
 *
 * The override is normalized HERE, inside the gate, so that ONLY a NON-EMPTY
 * STRING counts as an explicit override. `resolveDatabasePath('')` — and
 * `resolveDatabasePath(42)` — would fall back to the ambient
 * `TURSO_DATABASE_URL`, so an empty string and every non-string value are
 * replaced by the repository-local default BEFORE resolution; the ambient
 * variable is therefore never consulted for this gate.
 *
 * @param {object} [options] - Gate options.
 * @param {string} [options.databasePath] - Explicit database target. ONLY a
 *   non-empty string counts as an explicit override: an empty string — or
 *   any non-string value such as a number, a boolean, or an object — is
 *   treated as absent, and the repository-local default index is used.
 * @returns {Promise<{ pass: boolean, evidence: object, fixHint: string | null, owner: string }>}
 *   The gate contract result.
 * @example
 * ```js
 * const report = await runCortexMcpSmoke();
 * // → { pass: true, evidence: { databasePath: '<repo>/rag-index/data/turso-replica.sqlite' }, ... }
 * ```
 */
export async function runCortexMcpSmoke(options = {}) {
  const explicitPath = resolveExplicitDatabasePath(options.databasePath);
  const databasePath = resolveDatabasePath(explicitPath);
  const evidence = { databasePath };

  if (!existsSync(databasePath) || statSync(databasePath).size === 0) {
    return failReport(evidence, 'Semantic index is missing or empty.');
  }

  const server = createRepoCortexMcpServer({ databasePath });
  const statsResult = await invokeServerRequest(server, {
    method: 'tools/call',
    params: { name: 'index_stats', arguments: {} },
  });
  const stats = statsResult.structuredContent;
  evidence.stats = stats;

  if (statsResult.isError || !stats || Number(stats.total_chunks) < 1) {
    return failReport(evidence, 'index_stats did not report indexed chunks.');
  }

  const searchResult = await invokeServerRequest(server, {
    method: 'tools/call',
    params: {
      name: 'search_corpus',
      arguments: { query: 'NEAT activation', limit: 3 },
    },
  });
  const results = searchResult.structuredContent?.results ?? [];
  evidence.searchResults = results.length;

  if (searchResult.isError || results.length < 1) {
    return failReport(
      evidence,
      'search_corpus did not return results for NEAT activation.',
    );
  }

  return { pass: true, evidence, fixHint: null, owner: OWNER };
}

/**
 * Resolve the effective database override for the smoke gate.
 *
 * ONLY a non-empty string counts as an explicit override. An empty string —
 * and every truthy non-string value (a number, a boolean, an object) — is
 * treated as ABSENT, so the repository-local default index is used and the
 * ambient `TURSO_DATABASE_URL` is never consulted through
 * `resolveDatabasePath`.
 *
 * @param {unknown} candidate - The caller-supplied `databasePath` override.
 * @returns {string} The explicit override, or the repository-local default.
 * @example
 * ```js
 * resolveExplicitDatabasePath(42); // → '<repo>/rag-index/data/turso-replica.sqlite'
 * ```
 */
function resolveExplicitDatabasePath(candidate) {
  if (typeof candidate === 'string' && candidate !== '') {
    return candidate;
  }
  return defaultDatabasePath;
}

function failReport(evidence, message) {
  return {
    pass: false,
    evidence: { ...evidence, message },
    fixHint: CORTEX_FIX_HINT,
    owner: OWNER,
  };
}

function parseArgs(argv) {
  return {
    help: argv.includes('--help') || argv.includes('-h'),
    json: argv.includes('--json'),
    databasePath: argv
      .find((argument) => argument.startsWith('--databasePath='))
      ?.slice('--databasePath='.length),
  };
}

function printUsage() {
  console.log(
    [
      'Repo Cortex MCP smoke gate',
      '',
      'Usage:',
      '  node scripts/agent-customization/gates/cortex-mcp-smoke.mjs [--json] [--databasePath=<path>]',
      '  node scripts/agent-customization/gates/cortex-mcp-smoke.mjs --help',
      '',
      'Options:',
      '  --json                 Emit machine-readable gate JSON.',
      '  --databasePath=<path>  Override the semantic index database path.',
    ].join('\n'),
  );
}

async function main() {
  const options = parseArgs(process.argv.slice(2));
  if (options.help) {
    printUsage();
    return;
  }

  const report = await runCortexMcpSmoke(options);
  const text = options.json
    ? JSON.stringify(report, null, 2)
    : `${report.pass ? 'PASS' : 'FAIL'} cortex-mcp-smoke`;
  console.log(text);
}

if (
  process.argv[1] &&
  import.meta.url === pathToFileURL(process.argv[1]).href
) {
  process.chdir(MCP_REPO_ROOT);
  await main();
}
