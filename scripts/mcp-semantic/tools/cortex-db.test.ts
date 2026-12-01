/**
 * @module cortex-db.test
 * @description Red tests for the A1 schema enrichment read-side contract and
 * for the TR-S1-db database-path resolution contract.
 *
 * The schema migration must add `slice_id`, `step_number`, `phase`, and `status`
 * columns to the `chunks` table. `readChunk` must surface those columns as
 * first-class fields on the returned chunk object.
 *
 * The TR-S1-db resolver cases carry the RED cases FIRST and the GREEN
 * regression guards after them:
 * - RED — an explicit `databasePath` beats the ambient `TURSO_DATABASE_URL`.
 * - RED — a relative `databasePath` resolves to the repository-anchored
 *   `defaultDatabasePath`, independent of the launch working directory.
 * - GREEN — the documented cloud URL stays available VERBATIM when NO explicit
 *   path is given.
 * - GREEN — the compiled-in `defaultDatabasePath` is used when no ambient
 *   environment value is set.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { createClient } from '@libsql/client';

const REPO_ROOT = path.resolve();

/** Absolute `file:` URL of the module under test (CWD-independent import). */
const CORTEX_DB_MODULE_URL = pathToFileURL(
  path.join(REPO_ROOT, 'scripts', 'mcp-semantic', 'tools', 'cortex-db.mjs'),
).href;

/** Absolute `file:` URL of the compiled-in repository anchor module. */
const INIT_SCHEMA_MODULE_URL = pathToFileURL(
  path.join(REPO_ROOT, 'rag-index', 'init-schema.mjs'),
).href;

interface SliceReadReport {
  slice_id: string | null;
  step_number: number | null;
  phase: string | null;
  status: string | null;
}

/** Options for the child-process module evaluation. */
interface ModuleEvaluationOptions {
  /** Working directory of the child process (defaults to the repo root). */
  cwd?: string;
  /** Environment of the child process (defaults to the inherited environment). */
  env?: NodeJS.ProcessEnv;
}

/** Report returned by the `resolveDatabasePath()` child evaluation. */
interface ResolverReport {
  /** Compiled-in repository-anchored default database path. */
  defaultDatabasePath: string;
  /** Repository root the resolver anchors to. */
  repoRoot: string;
  /** Value returned by `resolveDatabasePath()` in the child process. */
  resolved: string;
}

const runModuleEvaluation = <Result>(
  source: string,
  options: ModuleEvaluationOptions = {},
): Result => {
  const output = execFileSync(
    process.execPath,
    ['--input-type=module', '--eval', source],
    {
      cwd: options.cwd ?? REPO_ROOT,
      encoding: 'utf8',
      env: options.env ?? process.env,
      maxBuffer: 8 * 1024 * 1024,
    },
  );
  const trimmed = output.trim();
  if (trimmed.length === 0) {
    throw new Error('Module evaluation produced empty output');
  }
  return JSON.parse(trimmed) as Result;
};

/**
 * Build a deterministic child environment.
 *
 * An `undefined` override DELETES the variable, so a case can state "no
 * ambient TURSO_* value" without depending on the host environment.
 */
const buildChildEnv = (
  overrides: Record<string, string | undefined> = {},
): NodeJS.ProcessEnv => {
  const env: NodeJS.ProcessEnv = { ...process.env, ...overrides };
  for (const key of Object.keys(env)) {
    if (env[key] === undefined) delete env[key];
  }
  return env;
};

/**
 * Evaluate `resolveDatabasePath()` inside a child process so the ambient
 * `TURSO_*` environment and the launch working directory are under test
 * control instead of inherited from the Jest worker.
 */
const runResolverEvaluation = (options: {
  cwd?: string;
  env?: NodeJS.ProcessEnv;
  explicitPath?: string;
} = {}): ResolverReport => {
  const invocation =
    options.explicitPath === undefined
      ? 'resolveDatabasePath()'
      : `resolveDatabasePath(${JSON.stringify(options.explicitPath)})`;
  const source = `
    import { resolveDatabasePath } from ${JSON.stringify(CORTEX_DB_MODULE_URL)};
    import { defaultDatabasePath, repoRoot } from ${JSON.stringify(INIT_SCHEMA_MODULE_URL)};

    console.log(JSON.stringify({
      defaultDatabasePath,
      repoRoot,
      resolved: ${invocation},
    }));
  `;
  return runModuleEvaluation<ResolverReport>(source, {
    cwd: options.cwd,
    env: options.env,
  });
};

async function makeSliceMetadataFixture(): Promise<{
  databasePath: string;
  tempDir: string;
}> {
  const tempDir = fs.mkdtempSync(
    path.join(os.tmpdir(), 'cortex-db-slice-meta-'),
  );
  const databasePath = path.join(tempDir, 'corpus.sqlite');
  const db = createClient({ url: 'file:' + databasePath });
  try {
    await db.executeMultiple(`
      CREATE TABLE documents (
        doc_id INTEGER PRIMARY KEY,
        file_path TEXT NOT NULL UNIQUE,
        doc_family TEXT NOT NULL,
        mtime_ms INTEGER NOT NULL,
        file_size INTEGER NOT NULL,
        sha256 TEXT NOT NULL,
        indexed_at INTEGER NOT NULL
      );
      CREATE TABLE chunks (
        chunk_id INTEGER PRIMARY KEY,
        doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
        chunk_index INTEGER NOT NULL,
        heading_path TEXT,
        body_text TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        parent_chunk_id INTEGER,
        depth INTEGER NOT NULL DEFAULT 0,
        context_header TEXT,
        symbol_name TEXT,
        signature_text TEXT,
        jsdoc_text TEXT,
        export_type TEXT,
        module_path TEXT,
        arch_layer TEXT,
        jsdoc_quality TEXT,
        jsdoc_word_count INTEGER,
        cyclomatic_complexity INTEGER,
        test_coverage TEXT,
        source_path_pattern TEXT,
        slice_id TEXT,
        step_number INTEGER,
        phase TEXT,
        status TEXT,
        UNIQUE(doc_id, chunk_index)
      );
      INSERT INTO documents (doc_id, file_path, doc_family, mtime_ms, file_size, sha256, indexed_at)
        VALUES (1, 'plans/example.plans.md', 'plan', 1, 100, 'fake', 1);
      INSERT INTO chunks (chunk_id, doc_id, chunk_index, body_text, char_start, char_end, slice_id, step_number, phase, status)
        VALUES (1, 1, 0, 'Slice body text', 0, 17, 'A1-red-tests', 1, 'A', '[PLANNED]');
    `);
  } finally {
    await db.close();
  }
  return { databasePath, tempDir };
}

describe('cortex-db.mjs', () => {
  describe('readChunk', () => {
    it('returns slice_id, step_number, phase, and status when columns exist', async () => {
      const { databasePath, tempDir } = await makeSliceMetadataFixture();
      try {
        const report = runModuleEvaluation<SliceReadReport>(`
          import { createClient } from '@libsql/client';
          import { readChunk } from './scripts/mcp-semantic/tools/cortex-db.mjs';

          const client = createClient({ url: 'file:' + ${JSON.stringify(databasePath)} });
          const chunk = await readChunk(client, 1);
          await client.close();
          console.log(JSON.stringify({
            slice_id: chunk.slice_id ?? null,
            step_number: chunk.step_number ?? null,
            phase: chunk.phase ?? null,
            status: chunk.status ?? null,
          }));
        `);

        expect(report).toEqual({
          slice_id: 'A1-red-tests',
          step_number: 1,
          phase: 'A',
          status: '[PLANNED]',
        });
      } finally {
        try {
          fs.rmSync(tempDir, { recursive: true, force: true });
        } catch {
          // Ignore best-effort cleanup failures.
        }
      }
    });
  });

  describe('resolveDatabasePath', () => {
    it('returns the explicit database path instead of the ambient TURSO_DATABASE_URL', () => {
      const explicitPath = path.join(
        os.tmpdir(),
        'cortex-db-explicit.sqlite',
      );
      const report = runResolverEvaluation({
        explicitPath,
        env: buildChildEnv({
          TURSO_DATABASE_URL: 'libsql://your-db.turso.io',
        }),
      });

      expect(report.resolved).toBe(path.resolve(explicitPath));
    });

    it('resolves a relative database path to the repository-anchored default path regardless of the child working directory', () => {
      const report = runResolverEvaluation({
        explicitPath: 'rag-index/data/turso-replica.sqlite',
        cwd: os.tmpdir(),
        env: buildChildEnv({
          TURSO_DATABASE_URL: undefined,
          TURSO_SYNC_URL: undefined,
          TURSO_AUTH_TOKEN: undefined,
        }),
      });

      expect(report.resolved).toBe(report.defaultDatabasePath);
      expect(report.resolved.startsWith(report.repoRoot)).toBe(true);
    });

    it('returns the documented cloud URL verbatim when no explicit path is given', () => {
      const report = runResolverEvaluation({
        env: buildChildEnv({
          TURSO_DATABASE_URL: 'libsql://my-db.turso.io',
        }),
      });

      expect(report.resolved).toBe('libsql://my-db.turso.io');
    });

    it('falls back to the compiled-in default database path when no environment value is set', () => {
      const report = runResolverEvaluation({
        env: buildChildEnv({
          TURSO_DATABASE_URL: undefined,
          TURSO_SYNC_URL: undefined,
          TURSO_AUTH_TOKEN: undefined,
        }),
      });

      expect(report.resolved).toBe(report.defaultDatabasePath);
    });
  });
});
