/**
 * @module pre-dispatch-freshness-hook.test
 * @description Jest unit tests for the pre-dispatch freshness hook.
 *
 * Mocks `node:child_process` (spawn/spawnSync) and `node:fs` to verify
 * staleness detection, background reindex triggering, and graceful error
 * handling. All imports of the module-under-test are dynamic after the mock
 * is installed.
 *
 * THE FOUR SPAWN SITES AND THE SHARED SANITIZED ENVIRONMENT
 *
 * This hook spawns FOUR children: the background `build-index` process, the
 * background `embed-index` process chained onto its successful exit, and the
 * synchronous `build-index`/`embed-index` pair. EVERY one of them must be
 * handed the environment produced by the shared builder in
 * `scripts/agent-customization/mcp-env.mjs`, so that no `TURSO_*` entry
 * reaches any child whatever its case.
 *
 * The shared builder is MOCKED here and the mock DELEGATES to the real
 * implementation. That buys two proofs at once: the recorded call count
 * shows the hook consults the SHARED builder instead of defining a second
 * copy of the filter, and the recorded result object reaches the child BY
 * IDENTITY. The environment assertions then drive the hook's OWN spawn paths
 * and read the environment a REAL child process observed.
 *
 * The real implementation is reached through the STATIC import of
 * `../mcp-env.mjs` at the top of this file. A static import is resolved when
 * the module graph is LINKED, which happens before this file's body runs, so
 * it yields the real builder — while the `jest.unstable_mockModule` call
 * below, which runs in the body, only ever affects the hook's own dynamic
 * import of that module.
 */
import { jest } from '@jest/globals';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

import { buildSanitizedEnv as sharedBuildSanitizedEnv } from '../mcp-env.mjs';

const mockSpawn = jest.fn();
const mockSpawnSync = jest.fn();
const mockChild = {
  pid: 4242,
  unref: jest.fn(),
  on: jest.fn(),
};

jest.unstable_mockModule('node:child_process', () => ({
  spawn: (...args) => {
    mockSpawn(...args);
    return mockChild;
  },
  spawnSync: (...args) => {
    const result = mockSpawnSync(...args);
    return result ?? { status: 0, stdout: '', stderr: '' };
  },
}));

const mockExistsSync = jest.fn();
const mockReadFileSync = jest.fn();
const mockWriteFileSync = jest.fn();
const mockAppendFileSync = jest.fn();
const mockMkdirSync = jest.fn();

jest.unstable_mockModule('node:fs', () => ({
  existsSync: (...args) => mockExistsSync(...args),
  readFileSync: (...args) => mockReadFileSync(...args),
  writeFileSync: (...args) => mockWriteFileSync(...args),
  appendFileSync: (...args) => mockAppendFileSync(...args),
  mkdirSync: (...args) => mockMkdirSync(...args),
}));

/**
 * Calls the hook made to the SHARED sanitized-environment builder.
 *
 * The mock DELEGATES to the real implementation, so the environment the hook
 * hands to its children keeps the shared semantics while the call itself
 * becomes observable.
 *
 * @type {{ sourceEnv: Record<string, string | undefined> | undefined, result: Record<string, string> }[]}
 */
const sharedBuilderCalls = [];

jest.unstable_mockModule('../mcp-env.mjs', () => ({
  buildSanitizedEnv: (sourceEnv) => {
    const result = sharedBuildSanitizedEnv(sourceEnv);
    sharedBuilderCalls.push({ sourceEnv, result });
    return result;
  },
}));

/**
 * The REAL `spawnSync`, required directly so the environment assertions can
 * observe what an actual child process sees. The mocked registry entry for
 * `node:child_process` replaces `spawn`/`spawnSync` only; `requireActual`
 * bypasses it.
 */
const { spawnSync: spawnRealChild } = jest.requireActual('node:child_process');

/**
 * The REAL `readFileSync`, required directly so the "no second copy" check
 * can read the hook's own source. The mocked registry entry for `node:fs`
 * replaces the filesystem only; `requireActual` bypasses it.
 */
const { readFileSync: readFileReal } = jest.requireActual('node:fs');

/**
 * Path of the hook under test, used by the "no second copy" source check.
 */
const HOOK_SOURCE_PATH = fileURLToPath(
  new URL('./pre-dispatch-freshness-hook.mjs', import.meta.url),
);

const {
  checkStaleness,
  readManifestTimestamp,
  runReindexBackground,
  runReindexSync,
  parseEnvInt,
  safeLog,
} = await import('./pre-dispatch-freshness-hook.mjs');

/**
 * Ambient, non-`TURSO_*` variable the child is expected to keep.
 */
const AMBIENT_ENV_PROBE_KEY = 'NEATAPTIC_PRE_DISPATCH_ENV_PROBE';

/**
 * Ambient `TURSO_*` variables in mixed case, all of which must not survive.
 */
const AMBIENT_TURSO_OVERRIDES = {
  TURSO_DATABASE_URL: 'libsql://ambient.turso.io',
  TURSO_AUTH_TOKEN: 'ambient-token',
  turso_sync_url: 'libsql://sync.turso.io',
};

/**
 * Run `probe` under a controlled ambient environment that carries `TURSO_*`
 * entries in mixed case plus one variable every child must keep.
 *
 * The ambient overrides stay applied until the probe returns, so a hook that
 * hands its child NO explicit environment is caught even on a machine whose
 * ambient environment carries no `TURSO_*` entry.
 *
 * @param {() => T} probe - The code to run under the controlled environment.
 * @returns {T} Whatever the probe returned.
 * @template T
 */
function withAmbientOverrides(probe) {
  const controlledKeys = [
    ...Object.keys(AMBIENT_TURSO_OVERRIDES),
    AMBIENT_ENV_PROBE_KEY,
  ];
  const originals = controlledKeys.map((key) => [key, process.env[key]]);

  Object.assign(process.env, {
    ...AMBIENT_TURSO_OVERRIDES,
    [AMBIENT_ENV_PROBE_KEY]: 'kept',
  });

  try {
    return probe();
  } finally {
    for (const [key, original] of originals) {
      if (original === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = original;
      }
    }
  }
}

/**
 * Spawn a REAL child process that reports the environment it observed.
 *
 * @param {Record<string, string>} childEnv - Environment handed to the child.
 * @returns {Record<string, string>} The environment the child reported.
 */
function observeRealChildEnv(childEnv) {
  const reporter = spawnRealChild(
    process.execPath,
    ['-e', 'process.stdout.write(JSON.stringify(process.env));'],
    { encoding: 'utf8', env: childEnv ?? { ...process.env } },
  );
  assert.strictEqual(
    reporter.status,
    0,
    `environment reporter child failed (status ${String(reporter.status)}): ${reporter.stderr ?? ''}`,
  );
  return JSON.parse(reporter.stdout);
}

/**
 * Collect the environment keys that belong to the `TURSO_*` family, whatever
 * their case.
 *
 * @param {Record<string, string>} environment - The environment to inspect.
 * @returns {string[]} The surviving `TURSO_*` keys.
 */
function survivingTursoKeys(environment) {
  return Object.keys(environment ?? {}).filter((key) =>
    key.toUpperCase().startsWith('TURSO_'),
  );
}

/**
 * Drive the background `build-index` spawn site and return the options that
 * child was handed.
 *
 * @returns {Record<string, unknown>} The spawn options.
 */
function captureBackgroundBuildIndexSpawn() {
  runReindexBackground();
  const spawnCall = mockSpawn.mock.calls.at(-1);
  assert.ok(spawnCall, 'the hook must spawn the background build-index child');
  return spawnCall[2] ?? {};
}

/**
 * Drive the background `embed-index` spawn site — the child chained onto a
 * successful `build-index` exit — and return the options it was handed.
 *
 * @returns {Record<string, unknown>} The spawn options.
 */
function captureBackgroundEmbedIndexSpawn() {
  runReindexBackground();
  const exitCall = mockChild.on.mock.calls.find((call) => call[0] === 'exit');
  assert.ok(exitCall, 'the hook must register an exit handler on the child');
  exitCall[1](0);
  const spawnCall = mockSpawn.mock.calls.at(-1);
  assert.ok(spawnCall, 'the hook must spawn the background embed-index child');
  return spawnCall[2] ?? {};
}

/**
 * Drive the synchronous `build-index` spawn site and return the options that
 * child was handed.
 *
 * @returns {Record<string, unknown>} The spawn options.
 */
function captureSyncBuildIndexSpawn() {
  runReindexSync();
  const syncCall = mockSpawnSync.mock.calls[0];
  assert.ok(syncCall, 'the hook must run the synchronous build-index child');
  return syncCall[2] ?? {};
}

/**
 * Drive the synchronous `embed-index` spawn site and return the options that
 * child was handed.
 *
 * @returns {Record<string, unknown>} The spawn options.
 */
function captureSyncEmbedIndexSpawn() {
  runReindexSync();
  const syncCall = mockSpawnSync.mock.calls[1];
  assert.ok(syncCall, 'the hook must run the synchronous embed-index child');
  return syncCall[2] ?? {};
}

/**
 * The FOUR spawn sites of the hook, each with the shared-builder calls it
 * is expected to make while the site is driven.
 *
 * The background `embed-index` site follows a first spawn in the SAME run,
 * so it consults the shared builder twice: once for the build-index child
 * and once for its own. The synchronous pair always runs both children in
 * ONE call, so both synchronous sites see two calls. The background
 * build-index site is the only one that spawns a single child.
 *
 * `builderCallIndex` selects the shared-builder call whose result belongs to
 * the child of THIS site.
 */
const SPAWN_SITES = [
  {
    name: 'background build-index spawn site',
    expectedBuilderCalls: 1,
    builderCallIndex: 0,
    capture: captureBackgroundBuildIndexSpawn,
  },
  {
    name: 'background embed-index spawn site',
    expectedBuilderCalls: 2,
    builderCallIndex: 1,
    capture: captureBackgroundEmbedIndexSpawn,
  },
  {
    name: 'synchronous build-index spawn site',
    expectedBuilderCalls: 2,
    builderCallIndex: 0,
    capture: captureSyncBuildIndexSpawn,
  },
  {
    name: 'synchronous embed-index spawn site',
    expectedBuilderCalls: 2,
    builderCallIndex: 1,
    capture: captureSyncEmbedIndexSpawn,
  },
];

/**
 * Drive one spawn site under a controlled ambient environment and report the
 * options handed to the child together with the shared-builder calls the
 * hook made while doing so.
 *
 * @param {() => Record<string, unknown>} capture - The spawn-site driver.
 * @returns {{
 *   options: Record<string, unknown>,
 *   builderCalls: { sourceEnv: unknown, result: Record<string, string> }[],
 * }} The spawn options and the shared-builder calls made during the drive.
 */
function observeSite(capture) {
  return withAmbientOverrides(() => {
    const callsBefore = sharedBuilderCalls.length;
    const options = capture();
    return {
      options,
      builderCalls: sharedBuilderCalls.slice(callsBefore),
    };
  });
}

describe('pre-dispatch-freshness-hook', () => {
  beforeEach(() => {
    mockSpawn.mockClear();
    mockSpawnSync.mockClear();
    mockChild.unref.mockClear();
    mockChild.on.mockClear();
    mockExistsSync.mockClear();
    mockReadFileSync.mockClear();
    mockWriteFileSync.mockClear();
    mockAppendFileSync.mockClear();
    mockMkdirSync.mockClear();
    sharedBuilderCalls.length = 0;
    mockReadFileSync.mockReturnValue('{}');
  });

  describe('parseEnvInt', () => {
    it('returns the default when env var is not set', () => {
      delete process.env.TEST_GRACE;
      assert.strictEqual(parseEnvInt('TEST_GRACE', 300), 300);
    });

    it('parses a valid integer', () => {
      process.env.TEST_GRACE = '600';
      assert.strictEqual(parseEnvInt('TEST_GRACE', 300), 600);
      delete process.env.TEST_GRACE;
    });

    it('returns default for non-numeric values', () => {
      process.env.TEST_GRACE = 'abc';
      assert.strictEqual(parseEnvInt('TEST_GRACE', 300), 300);
      delete process.env.TEST_GRACE;
    });

    it('returns default for negative values', () => {
      process.env.TEST_GRACE = '-5';
      assert.strictEqual(parseEnvInt('TEST_GRACE', 300), 300);
      delete process.env.TEST_GRACE;
    });
  });

  describe('readManifestTimestamp', () => {
    it('returns null when manifest does not exist', () => {
      mockExistsSync.mockReturnValue(false);
      assert.strictEqual(readManifestTimestamp(), null);
    });

    it('returns families.plan.lastReindex from per-family manifest', () => {
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(
        JSON.stringify({
          lastReindex: 1600000000000,
          families: { plan: { lastReindex: 1700000000000 } },
        }),
      );
      assert.strictEqual(readManifestTimestamp(), 1700000000000);
    });

    it('falls back to global lastReindex when families.plan is absent', () => {
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(
        JSON.stringify({ lastReindex: 1650000000000 }),
      );
      assert.strictEqual(readManifestTimestamp(), 1650000000000);
    });

    it('returns null on malformed JSON', () => {
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue('{not json');
      assert.strictEqual(readManifestTimestamp(), null);
    });

    it('returns null when families.plan.lastReindex is not finite', () => {
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(
        JSON.stringify({
          families: { plan: { lastReindex: 'NaN' } },
        }),
      );
      assert.strictEqual(readManifestTimestamp(), null);
    });
  });

  describe('checkStaleness', () => {
    it('reports stale (Infinity age) when no manifest exists', () => {
      mockExistsSync.mockReturnValue(false);
      const result = checkStaleness(300, 300);
      assert.strictEqual(result.shouldReindex, true);
      assert.strictEqual(result.ageS, Infinity);
      assert.strictEqual(result.thresholdS, 600);
    });

    it('reports fresh when within grace window', () => {
      const recent = Date.now() - 100_000; // 100s ago
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(JSON.stringify({ lastReindex: recent }));
      const result = checkStaleness(300, 300);
      assert.strictEqual(result.shouldReindex, false);
      assert.ok(result.ageS >= 99 && result.ageS <= 102);
    });

    it('reports stale when beyond grace + threshold', () => {
      const old = Date.now() - 700_000; // 700s ago > 600s threshold
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(JSON.stringify({ lastReindex: old }));
      const result = checkStaleness(300, 300);
      assert.strictEqual(result.shouldReindex, true);
      assert.ok(result.ageS >= 698);
    });

    it('reports not stale when exactly at threshold boundary', () => {
      const boundary = Date.now() - 600_000; // exactly 600s
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockReturnValue(
        JSON.stringify({ lastReindex: boundary }),
      );
      const result = checkStaleness(300, 300);
      assert.strictEqual(result.shouldReindex, false);
    });
  });

  describe('manifest read-only contract', () => {
    it('does not write the freshness manifest during staleness checks', () => {
      mockExistsSync.mockReturnValue(false);
      checkStaleness(300, 300);
      assert.strictEqual(
        mockWriteFileSync.mock.calls.filter((call) =>
          String(call[0]).includes('freshness-manifest.json'),
        ).length,
        0,
      );
    });

    it('does not write the freshness manifest when triggering a background reindex', () => {
      mockExistsSync.mockReturnValue(false);
      runReindexBackground();
      assert.strictEqual(
        mockWriteFileSync.mock.calls.filter((call) =>
          String(call[0]).includes('freshness-manifest.json'),
        ).length,
        0,
      );
    });
  });

  describe('runReindexBackground', () => {
    it('spawns a detached build-index process and unrefs it', () => {
      runReindexBackground();
      assert.ok(mockSpawn.mock.calls.length >= 1);
      assert.ok(mockChild.unref.mock.calls.length >= 1);
      assert.ok(mockChild.on.mock.calls.length >= 1);

      const spawnArgs = mockSpawn.mock.calls[0];
      assert.strictEqual(spawnArgs[0], process.execPath);
      assert.ok(spawnArgs[1].includes('--force'));
      assert.strictEqual(spawnArgs[2].detached, true);
      assert.strictEqual(spawnArgs[2].stdio, 'ignore');
    });

    it('does not throw when spawn throws', () => {
      mockSpawn.mockImplementationOnce(() => {
        throw new Error('EAGAIN');
      });
      assert.doesNotThrow(() => runReindexBackground());
    });

    it('logs question mark when child pid is null', () => {
      const originalPid = mockChild.pid;
      mockChild.pid = null;
      runReindexBackground();
      mockChild.pid = originalPid;
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) => call[1].includes('pid ?')),
      );
    });

    it('spawns embed-index when build-index exits with code 0', () => {
      runReindexBackground();
      const exitCall = mockChild.on.mock.calls.find(
        (call) => call[0] === 'exit',
      );
      exitCall[1](0);
      assert.ok(mockSpawn.mock.calls.length >= 2);
    });

    it('logs question mark for embed child pid when null on exit code 0', () => {
      const originalPid = mockChild.pid;
      runReindexBackground();
      mockChild.pid = null;
      const exitCall = mockChild.on.mock.calls.find(
        (call) => call[0] === 'exit',
      );
      exitCall[1](0);
      mockChild.pid = originalPid;
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) => call[1].includes('pid ?')),
      );
    });

    it('logs exit code when build-index exits with non-zero code', () => {
      runReindexBackground();
      const exitCall = mockChild.on.mock.calls.find(
        (call) => call[0] === 'exit',
      );
      exitCall[1](1);
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('code 1'),
        ),
      );
    });

    it('logs embed-index spawn failure when spawn throws in exit callback', () => {
      runReindexBackground();
      mockSpawn.mockImplementationOnce(() => {
        throw new Error('embed spawn failed');
      });
      const exitCall = mockChild.on.mock.calls.find(
        (call) => call[0] === 'exit',
      );
      exitCall[1](0);
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('embed-index spawn failed'),
        ),
      );
    });
  });

  describe('runReindexSync', () => {
    it('calls spawnSync for build-index and embed-index', () => {
      runReindexSync();
      assert.ok(mockSpawnSync.mock.calls.length >= 2);
      const buildArgs = mockSpawnSync.mock.calls[0][1];
      assert.ok(buildArgs.includes('--force'));
      const embedArgs = mockSpawnSync.mock.calls[1][1];
      assert.ok(embedArgs.includes('--json'));
    });

    it('does not throw when spawnSync throws', () => {
      mockSpawnSync.mockImplementationOnce(() => {
        throw new Error('ENOENT');
      });
      assert.doesNotThrow(() => runReindexSync());
    });

    it('logs question mark when build status is null in sync reindex', () => {
      mockSpawnSync.mockReturnValueOnce({
        status: null,
        stdout: '',
        stderr: '',
      });
      runReindexSync();
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('status ?'),
        ),
      );
    });

    it('logs question mark when embed status is null in sync reindex', () => {
      mockSpawnSync
        .mockReturnValueOnce({ status: 0, stdout: '', stderr: '' })
        .mockReturnValueOnce({ status: null, stdout: '', stderr: '' });
      runReindexSync();
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('status ?'),
        ),
      );
    });
  });

  describe('spawned child environment', () => {
    for (const site of SPAWN_SITES) {
      describe(site.name, () => {
        it('hands the child an explicit environment without any TURSO_* entry whatever its case', () => {
          // Arrange + Act
          const { options } = observeSite(site.capture);

          // Assert — the child is handed an EXPLICIT environment, and the
          // ambient `TURSO_*` family does not survive in it.
          const childEnv = options.env;
          assert.ok(
            childEnv,
            'the spawn must hand the child an explicit sanitized environment',
          );
          assert.deepStrictEqual(survivingTursoKeys(childEnv), []);
          assert.strictEqual(childEnv[AMBIENT_ENV_PROBE_KEY], 'kept');
        });

        it('a real child spawned with the hook environment observes no TURSO_* entry', () => {
          // Arrange + Act — the reporter child received the very environment
          // the hook handed to its own child and reported what it observed.
          const { options } = observeSite(site.capture);
          const observedEnv = observeRealChildEnv(options.env);

          // Assert
          assert.deepStrictEqual(survivingTursoKeys(observedEnv), []);
          assert.strictEqual(observedEnv[AMBIENT_ENV_PROBE_KEY], 'kept');
        });

        it('the environment is the very object the shared builder produced', () => {
          // Arrange + Act
          const { options, builderCalls } = observeSite(site.capture);

          // Assert — the hook consulted the SHARED builder, and the child
          // received that builder's output object by identity rather than a
          // second copy of the filter.
          assert.strictEqual(
            builderCalls.length,
            site.expectedBuilderCalls,
            'the hook must consult the shared builder once per spawned child',
          );
          assert.strictEqual(
            options.env,
            builderCalls[site.builderCallIndex].result,
          );
        });
      });
    }

    it('imports the shared builder instead of defining a second copy of the filter', () => {
      // Arrange + Act
      const hookSource = readFileReal(HOOK_SOURCE_PATH, 'utf8');

      // Assert — the hook imports the ONE shared builder, and it keeps no
      // private copy of the `TURSO_*` prefix filter.
      assert.ok(
        hookSource.includes("from '../mcp-env.mjs'"),
        'the hook must import the shared builder from scripts/agent-customization/mcp-env.mjs',
      );
      assert.ok(
        !/['"`]TURSO_['"`]/.test(hookSource),
        'the hook must not define a second copy of the TURSO_* filter',
      );
    });
  });

  describe('safeLog', () => {
    it('appends a timestamped message', () => {
      safeLog('test event');
      assert.strictEqual(mockAppendFileSync.mock.calls.length, 1);
      assert.ok(mockAppendFileSync.mock.calls[0][1].includes('test event'));
    });

    it('does not throw when appendFileSync fails', () => {
      mockAppendFileSync.mockImplementationOnce(() => {
        throw new Error('ENOSPC');
      });
      assert.doesNotThrow(() => safeLog('test'));
    });
  });

  describe('main() flow', () => {
    it('logs fresh when index is within grace window', async () => {
      mockExistsSync.mockReturnValue(true);
      mockReadFileSync.mockImplementation((filePath) => {
        if (filePath === 0) return '{}';
        return JSON.stringify({ lastReindex: Date.now() });
      });
      const origWrite = process.stdout.write;
      const messages = [];
      process.stdout.write = (chunk) => {
        messages.push(String(chunk));
        return true;
      };
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) => call[1].includes('fresh')),
      );
    });

    it('runs sync reindex when wait_for_reindex is true', async () => {
      mockExistsSync.mockReturnValue(false);
      mockReadFileSync.mockImplementation((filePath) => {
        if (filePath === 0) return JSON.stringify({ wait_for_reindex: true });
        return '{}';
      });
      const origWrite = process.stdout.write;
      process.stdout.write = () => true;
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      assert.ok(mockSpawnSync.mock.calls.length >= 2);
    });

    it('logs fatal error message when main rejects with Error', async () => {
      mockExistsSync.mockReturnValue(false);
      mockReadFileSync.mockReturnValue('{}');
      const origWrite = process.stdout.write;
      let firstCall = true;
      process.stdout.write = () => {
        if (firstCall) {
          firstCall = false;
          throw new Error('write failed');
        }
        return true;
      };
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('fatal: write failed'),
        ),
      );
    });

    it('logs fatal message when main rejects with non-Error', async () => {
      mockExistsSync.mockReturnValue(false);
      mockReadFileSync.mockReturnValue('{}');
      const origWrite = process.stdout.write;
      let firstCall = true;
      process.stdout.write = () => {
        if (firstCall) {
          firstCall = false;
          throw 'string error';
        }
        return true;
      };
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      assert.ok(
        mockAppendFileSync.mock.calls.some((call) =>
          call[1].includes('fatal: string error'),
        ),
      );
    });

    it('returns empty object when stdin is empty', async () => {
      mockExistsSync.mockReturnValue(false);
      mockReadFileSync.mockReturnValue('');
      const origWrite = process.stdout.write;
      const messages = [];
      process.stdout.write = (chunk) => {
        messages.push(String(chunk));
        return true;
      };
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      const output = JSON.parse(messages[messages.length - 1].trim());
      assert.strictEqual(output.continue, true);
    });

    it('parses hook input when stdin is non-empty', async () => {
      mockExistsSync.mockReturnValue(false);
      mockReadFileSync.mockReturnValue('{}');
      const origWrite = process.stdout.write;
      const messages = [];
      process.stdout.write = (chunk) => {
        messages.push(String(chunk));
        return true;
      };
      jest.resetModules();
      await import('./pre-dispatch-freshness-hook.mjs');
      await new Promise((r) => setTimeout(r, 200));
      process.stdout.write = origWrite;
      const output = JSON.parse(messages[messages.length - 1].trim());
      assert.strictEqual(output.continue, true);
    });
  });
});
