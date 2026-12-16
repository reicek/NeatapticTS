/**
 * @module post-write-reindex-hook.test
 * @description Jest unit tests for the post-write auto-reindex hook.
 *
 * Mocks `node:child_process` spawn and `node:fs` to verify the hook triggers a
 * background reindex for write tools and no-ops for non-write tools. All
 * imports of the module-under-test are dynamic after the mock is installed.
 *
 * THE SPAWNED CHILD'S ENVIRONMENT
 *
 * The environment assertions drive the hook's OWN spawn path and then read the
 * environment a REAL child process observed. The shared builder is never
 * imported here: proving that the helper drops `TURSO_*` in isolation would
 * not prove that the HOOK hands that environment to its child.
 */
import { jest } from '@jest/globals';
import assert from 'node:assert/strict';

const mockSpawn = jest.fn();
const mockChild = {
  pid: 12345,
  unref: jest.fn(),
};

jest.unstable_mockModule('node:child_process', () => ({
  spawn: (...args) => {
    const result = mockSpawn(...args);
    return result ?? mockChild;
  },
}));

/**
 * The REAL `spawnSync`, required directly so the environment assertions can
 * observe what an actual child process sees. The mocked registry entry for
 * `node:child_process` replaces `spawn` only; `requireActual` bypasses it.
 */
const { spawnSync: spawnRealChild } = jest.requireActual('node:child_process');

/** Ambient, non-`TURSO_*` variable the child is expected to keep. */
const AMBIENT_ENV_PROBE_KEY = 'NEATAPTIC_POST_WRITE_ENV_PROBE';

/** Ambient `TURSO_*` variables in mixed case, all of which must not survive. */
const AMBIENT_TURSO_OVERRIDES = {
  TURSO_DATABASE_URL: 'libsql://ambient.turso.io',
  TURSO_AUTH_TOKEN: 'ambient-token',
  turso_sync_url: 'libsql://sync.turso.io',
};

const mockReadFileSync = jest.fn();
const mockAppendFileSync = jest.fn();
const mockMkdirSync = jest.fn();

jest.unstable_mockModule('node:fs', () => ({
  readFileSync: (...args) => mockReadFileSync(...args),
  appendFileSync: (...args) => mockAppendFileSync(...args),
  mkdirSync: (...args) => mockMkdirSync(...args),
}));

const {
  extractFilePath,
  triggerBackgroundReindex,
  safeLog,
  main,
  readHookInput,
} = await import('./post-write-reindex-hook.mjs');

/**
 * Drive the hook's spawn path under a controlled ambient environment and
 * report both the options the child was handed and the environment a REAL
 * child process observed when given those very options.
 *
 * The ambient overrides stay applied until the reporter child has been
 * spawned, so a hook that hands its child NO explicit environment is caught
 * even on a machine whose ambient environment carries no `TURSO_*` entry.
 *
 * @returns {{
 *   spawnOptions: Record<string, unknown>,
 *   observedEnv: Record<string, string>,
 * }} The spawn options and the environment the reporter child observed.
 */
function observeSpawnedChildEnvironment() {
  const originalEntries = Object.keys({
    ...AMBIENT_TURSO_OVERRIDES,
    [AMBIENT_ENV_PROBE_KEY]: '',
  }).map((key) => [key, process.env[key]]);

  Object.assign(process.env, {
    ...AMBIENT_TURSO_OVERRIDES,
    [AMBIENT_ENV_PROBE_KEY]: 'kept',
  });

  try {
    triggerBackgroundReindex('src/neat.ts');

    const spawnCall = mockSpawn.mock.calls.at(-1);
    assert.ok(spawnCall, 'the hook must spawn a child');
    const spawnOptions = spawnCall[2] ?? {};

    const reporter = spawnRealChild(
      process.execPath,
      ['-e', 'process.stdout.write(JSON.stringify(process.env));'],
      { encoding: 'utf8', env: spawnOptions.env ?? { ...process.env } },
    );
    assert.strictEqual(
      reporter.status,
      0,
      `environment reporter child failed (status ${String(reporter.status)}): ${reporter.stderr ?? ''}`,
    );

    return { spawnOptions, observedEnv: JSON.parse(reporter.stdout) };
  } finally {
    for (const [key, original] of originalEntries) {
      if (original === undefined) {
        delete process.env[key];
      } else {
        process.env[key] = original;
      }
    }
  }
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

describe('post-write-reindex-hook', () => {
  beforeEach(() => {
    mockSpawn.mockClear();
    mockSpawn.mockReturnValue(mockChild);
    mockChild.unref.mockClear();
    mockReadFileSync.mockClear();
    mockAppendFileSync.mockClear();
    mockMkdirSync.mockClear();
    mockReadFileSync.mockReturnValue('{}');
  });

  describe('extractFilePath', () => {
    it('extracts path from tool_input', () => {
      const result = extractFilePath({ tool_input: { path: 'src/neat.ts' } });
      assert.strictEqual(result, 'src/neat.ts');
    });

    it('extracts file_path from arguments', () => {
      const result = extractFilePath({
        arguments: { file_path: 'src/neat.ts' },
      });
      assert.strictEqual(result, 'src/neat.ts');
    });

    it('extracts path from top-level hook input', () => {
      const result = extractFilePath({ path: 'src/neat.ts' });
      assert.strictEqual(result, 'src/neat.ts');
    });

    it('returns null when no path field exists', () => {
      assert.strictEqual(extractFilePath({ tool_input: {} }), null);
      assert.strictEqual(extractFilePath({}), null);
      assert.strictEqual(extractFilePath(null), null);
    });

    it('ignores empty string paths', () => {
      assert.strictEqual(extractFilePath({ path: '  ' }), null);
      assert.strictEqual(extractFilePath({ path: '' }), null);
    });
  });

  describe('triggerBackgroundReindex', () => {
    it('spawns a detached node process and unrefs it', () => {
      triggerBackgroundReindex('src/neat.ts');
      assert.strictEqual(mockSpawn.mock.calls.length, 1);
      assert.strictEqual(mockChild.unref.mock.calls.length, 1);

      const spawnArgs = mockSpawn.mock.calls[0];
      assert.strictEqual(spawnArgs[0], process.execPath);
      assert.strictEqual(spawnArgs[1][0], '--input-type=module');
      assert.strictEqual(spawnArgs[1][1], '-e');
      assert.ok(spawnArgs[1][2].includes('reindexFiles'));
      assert.ok(spawnArgs[1][2].includes('src/neat.ts'));
      assert.strictEqual(spawnArgs[2].detached, true);
      assert.strictEqual(spawnArgs[2].stdio, 'ignore');
    });

    it('logs to the reindex log when spawning', () => {
      triggerBackgroundReindex('src/neat.ts');
      assert.ok(mockAppendFileSync.mock.calls.length > 0);
      const logLine = mockAppendFileSync.mock.calls[0][1];
      assert.ok(logLine.includes('post-write-reindex'));
      assert.ok(logLine.includes('src/neat.ts'));
    });

    it('does not throw when spawn throws', () => {
      mockSpawn.mockImplementationOnce(() => {
        throw new Error('spawn EAGAIN');
      });
      assert.doesNotThrow(() => triggerBackgroundReindex('src/neat.ts'));
    });

    it('logs "pid ?" when the spawned child has no pid', () => {
      mockSpawn.mockImplementationOnce(() => ({
        unref: jest.fn(),
      }));
      triggerBackgroundReindex('src/neat.ts');
      assert.ok(mockAppendFileSync.mock.calls.length > 0);
      const logLine = mockAppendFileSync.mock.calls[0][1];
      assert.ok(logLine.includes('pid ?'));
    });
  });

  describe('spawned child environment', () => {
    it('hands the child an environment without a TURSO_* entry whatever its case', () => {
      // Arrange + Act
      const { spawnOptions } = observeSpawnedChildEnvironment();

      // Assert — the child is handed an EXPLICIT environment, and the ambient
      // `TURSO_*` family does not survive in it.
      const childEnv = spawnOptions.env;
      assert.ok(
        childEnv,
        'the spawn must hand the child an explicit sanitized environment',
      );
      assert.deepStrictEqual(survivingTursoKeys(childEnv), []);
      assert.strictEqual(childEnv.TURSO_DATABASE_URL, undefined);
      assert.strictEqual(childEnv[AMBIENT_ENV_PROBE_KEY], 'kept');
    });

    it('a real child spawned with the hook environment observes no TURSO_* entry', () => {
      // Arrange + Act — the reporter child received the very environment the
      // hook handed to its own child and reported what it observed.
      const { observedEnv } = observeSpawnedChildEnvironment();

      // Assert
      assert.deepStrictEqual(survivingTursoKeys(observedEnv), []);
      assert.strictEqual(observedEnv.TURSO_DATABASE_URL, undefined);
      assert.strictEqual(observedEnv[AMBIENT_ENV_PROBE_KEY], 'kept');
    });
  });

  describe('safeLog', () => {
    it('appends a timestamped message', () => {
      safeLog('test message');
      assert.strictEqual(mockAppendFileSync.mock.calls.length, 1);
      assert.ok(mockAppendFileSync.mock.calls[0][1].includes('test message'));
    });

    it('does not throw when appendFileSync fails', () => {
      mockAppendFileSync.mockImplementationOnce(() => {
        throw new Error('ENOENT');
      });
      assert.doesNotThrow(() => safeLog('test'));
    });
  });

  describe('main', () => {
    let writeSpy;

    beforeEach(() => {
      writeSpy = jest
        .spyOn(process.stdout, 'write')
        .mockImplementation(() => true);
    });

    afterEach(() => {
      writeSpy.mockRestore();
    });

    it('writes continue:true for non-write tools', () => {
      main({ tool_name: 'read', tool_input: { path: 'src/foo.ts' } });
      assert.strictEqual(writeSpy.mock.calls.length, 1);
      assert.strictEqual(writeSpy.mock.calls[0][0], '{"continue":true}\n');
      assert.strictEqual(mockSpawn.mock.calls.length, 0);
    });

    it('writes continue:true when a write tool has no filePath', () => {
      main({ tool_name: 'edit', tool_input: {} });
      assert.strictEqual(writeSpy.mock.calls.length, 1);
      assert.strictEqual(writeSpy.mock.calls[0][0], '{"continue":true}\n');
      assert.strictEqual(mockSpawn.mock.calls.length, 0);
    });

    it('triggers reindex and writes context for a write tool with a path', () => {
      main({ tool_name: 'edit', tool_input: { path: 'src/foo.ts' } });
      assert.strictEqual(mockSpawn.mock.calls.length, 1);
      assert.strictEqual(writeSpy.mock.calls.length, 1);
      const output = JSON.parse(writeSpy.mock.calls[0][0]);
      assert.strictEqual(output.continue, true);
      assert.strictEqual(
        output.hookSpecificOutput.hookEventName,
        'PostToolUse',
      );
      assert.ok(
        output.hookSpecificOutput.additionalContext.includes('src/foo.ts'),
      );
    });
  });

  describe('readHookInput', () => {
    it('returns {} when stdin is empty', () => {
      mockReadFileSync.mockReturnValue('');
      assert.deepStrictEqual(readHookInput(), {});
    });

    it('parses valid JSON from stdin', () => {
      mockReadFileSync.mockReturnValue('{"tool_name":"edit"}');
      assert.deepStrictEqual(readHookInput(), { tool_name: 'edit' });
    });

    it('returns {} when JSON parsing fails', () => {
      mockReadFileSync.mockReturnValue('not json');
      assert.deepStrictEqual(readHookInput(), {});
    });
  });
});
