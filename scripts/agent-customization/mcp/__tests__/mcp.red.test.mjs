import assert from 'node:assert/strict';
import { rmSync } from 'node:fs';
import { mkdtemp, readFile, rm, unlink, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { describe, it } from 'node:test';

import {
  createMcpServer,
  createSelfCheckReport,
  MCP_REPO_ROOT,
  selfCheckError,
} from '../mcp-utils.mjs';
import {
  loadActivePlanContext,
  resolveEffectivePlanPath,
} from '../mcp-plan-utils.mjs';
import {
  buildDeliveredTokenUsage,
  createWorkflowTools,
  toStableReasonToken,
} from '../neataptic-workflow-mcp.mjs';

const MCP_CONFIG_PATH = path.resolve(
  import.meta.dirname,
  '../../../../.vscode/mcp.json',
);
const SESSION_OVERRIDE_PATH = path.join(
  MCP_REPO_ROOT,
  'data',
  'mcp-session-override.json',
);
const TEMP_PLAN_BODY = `# Test Plan

## Implementation phases

### Phase 1 — Test [WIP]

#### Step 01: Active step [WIP]

\`\`\`yaml
phase: 1
step: 1
status: '[WIP]'
agent: '00-helping'
goal: 'implementing'
slices:
  - slice_id: measure-slice
    title: Measure slice
    status: '[WIP]'
\`\`\`

## Validation gates

- none
`;

/**
 * The absolute paths of the temporary plans written by {@link writeTempPlan}.
 *
 * The set is drained by the process-exit handler, so an abrupt exit cannot
 * leave a temporary plan behind in the repository's `plans/` directory, where
 * the plan loader would later read it as a live plan.
 *
 * @type {Set<string>}
 */
const TEMP_PLAN_ABSOLUTE_PATHS = new Set();

/**
 * Write the temporary single-[WIP]-phase plan into `plans/`.
 *
 * The plan is anchored to the repository root, not to the current working
 * directory, so the fixture resolves to the same file from any caller.
 *
 * @returns {Promise<string>} The repo-relative plan path.
 */
async function writeTempPlan() {
  const fileName = `__test-tr-s2-measure-${Math.random()
    .toString(36)
    .slice(2)}.plans.md`;
  const absolutePath = path.join(MCP_REPO_ROOT, 'plans', fileName);
  await writeFile(absolutePath, TEMP_PLAN_BODY, 'utf8');
  TEMP_PLAN_ABSOLUTE_PATHS.add(absolutePath);
  return path.relative(MCP_REPO_ROOT, absolutePath).replace(/\\/g, '/');
}

/**
 * Delete the temporary plan and, when one is given, the temporary telemetry sinks.
 *
 * @param {string} planPath - The repo-relative plan path.
 * @param {string} [tempDirectory] - The temporary telemetry directory.
 * @returns {Promise<void>} Resolves when the artifacts are gone.
 */
async function removeTempArtifacts(planPath, tempDirectory) {
  const absolutePlanPath = path.join(MCP_REPO_ROOT, planPath);
  TEMP_PLAN_ABSOLUTE_PATHS.delete(absolutePlanPath);
  try {
    await unlink(absolutePlanPath);
  } catch {
    // The plan is already gone — nothing to delete.
  }
  if (tempDirectory) {
    await rm(tempDirectory, { recursive: true, force: true });
  }
}

/**
 * Remove every recorded temporary plan when the process exits.
 *
 * The handler is registered once at module scope, so an abrupt exit - a failed
 * assertion or an unhandled rejection - cannot leave a temporary plan behind
 * in the repository's `plans/` directory.
 *
 * @returns {void} Nothing.
 */
function removeRecordedTempPlans() {
  for (const planPath of TEMP_PLAN_ABSOLUTE_PATHS) {
    try {
      rmSync(planPath, { force: true });
    } catch {
      // The plan is already gone — nothing to delete.
    }
  }
  TEMP_PLAN_ABSOLUTE_PATHS.clear();
}

process.once('exit', removeRecordedTempPlans);

describe('MCP hardening red contracts', () => {
  describe('RED contracts', () => {
    it('rejects archived completed plan arguments in .vscode/mcp.json', async () => {
      const mcpConfigText = await readFile(MCP_CONFIG_PATH, 'utf8');
      const mcpConfig = JSON.parse(mcpConfigText);
      const archivedPlanArgs = Object.values(mcpConfig.servers ?? {}).flatMap(
        (serverConfig) =>
          Array.isArray(serverConfig?.args)
            ? serverConfig.args.filter(
                (argumentValue) =>
                  typeof argumentValue === 'string' &&
                  argumentValue.startsWith('--plan=plans/completed/'),
              )
            : [],
      );

      assert.deepStrictEqual(archivedPlanArgs, []);
    });

    it('supports resources/list without rejecting', async () => {
      const server = createMcpServer({
        serverName: 't',
        serverVersion: '0',
        tools: [],
      });
      const dispatchPromise = server.dispatch({
        jsonrpc: '2.0',
        id: 1,
        method: 'resources/list',
      });

      await assert.doesNotReject(dispatchPromise);
    });

    it('supports prompts/list without rejecting', async () => {
      const server = createMcpServer({
        serverName: 't',
        serverVersion: '0',
        tools: [],
      });
      const dispatchPromise = server.dispatch({
        jsonrpc: '2.0',
        id: 1,
        method: 'prompts/list',
      });

      await assert.doesNotReject(dispatchPromise);
    });
  });

  describe('GREEN contracts', () => {
    it('returns the expected selfCheckError shape', () => {
      const errorIssue = selfCheckError('test-path', 'test-msg');

      assert.deepStrictEqual(errorIssue, {
        severity: 'error',
        path: 'test-path',
        message: 'test-msg',
      });
    });

    it('marks createSelfCheckReport as not ok when one error is present', () => {
      const errorIssue = selfCheckError('x', 'y');
      const report = createSelfCheckReport('test', [errorIssue]);

      assert.strictEqual(report.ok, false);
    });

    it('throws when loadActivePlanContext is given a completed plan archive', async () => {
      const completedPlanLoad = loadActivePlanContext(
        'plans/completed/workspace-mcp-registration.plans.md',
      );

      await assert.rejects(
        completedPlanLoad,
        /Expected exactly one \[WIP\] phase/,
      );
    });

    it('loads active context when the validation heading includes validation gates', async () => {
      const planPath = await writeTempPlan();

      try {
        const planText = await readFile(
          path.join(MCP_REPO_ROOT, planPath),
          'utf8',
        );
        const phaseMatches = [
          ...planText.matchAll(/^### Phase (\d+) —[^\n]*\[WIP\]/gmu),
        ];
        const stepMatches = [
          ...planText.matchAll(/^#### Step (\S+)\s*[:\-—][^\n]*\[WIP\]/gmu),
        ];

        assert.strictEqual(
          phaseMatches.length,
          1,
          'the fixture declares exactly one [WIP] phase',
        );
        assert.strictEqual(
          stepMatches.length,
          1,
          'the fixture declares exactly one [WIP] step',
        );

        const activePlanContext = await loadActivePlanContext(planPath);

        assert.strictEqual(
          activePlanContext.activePhase.number,
          Number(phaseMatches[0][1]),
          'the loaded phase number is the fixture [WIP] phase number',
        );
        assert.strictEqual(
          activePlanContext.activeStep.number,
          Number(stepMatches[0][1]),
          'the loaded step number is the fixture [WIP] step number',
        );
        assert.strictEqual(
          activePlanContext.activeStep.metadata.agent,
          '00-helping',
          'the loaded step metadata names the dispatching agent',
        );
        assert.strictEqual(
          activePlanContext.activeStep.metadata.goal,
          'implementing',
          'the loaded step metadata names the dispatching goal',
        );
      } finally {
        await removeTempArtifacts(planPath);
      }
    });

    it('prefers the session override plan path over the startup plan path', async () => {
      const override = JSON.parse(
        await readFile(SESSION_OVERRIDE_PATH, 'utf8'),
      );
      const startupPlanPath = 'plans/never-the-startup-path.plans.md';
      const resolvedPlanPath = await resolveEffectivePlanPath(
        {},
        startupPlanPath,
      );

      assert.strictEqual(resolvedPlanPath, override.plan_path);
      assert.notStrictEqual(resolvedPlanPath, startupPlanPath);
    });
  });
});

describe('AC-02A measurement posture names the real cause', () => {
  /**
   * Run one slice-context scenario against a temporary plan.
   *
   * The dispatch record and the observation log are written into a temporary
   * directory, so the scenario never touches the real telemetry sink.
   *
   * @param {Function | null} searchContextFn - The injectable corpus client.
   * @param {(tool: { handler: Function }, planPath: string) => Promise<void>} run - The scenario body.
   * @returns {Promise<void>} Resolves when the scenario and its cleanup are done.
   */
  async function withMeasureScenario(searchContextFn, run) {
    const planPath = await writeTempPlan();
    const tempDirectory = await mkdtemp(
      path.join(os.tmpdir(), 'tr-s2-measure-'),
    );
    try {
      const tools = createWorkflowTools({
        planPath,
        searchContextFn,
        attributionProbeReader: async () => null,
        dispatchRecordDirectory: path.join(tempDirectory, 'dispatch-records'),
        observationLogPath: path.join(tempDirectory, 'observations.log'),
      });
      const tool = tools.find((entry) => entry.name === 'get_slice_context');

      await run(tool, planPath);
    } finally {
      await removeTempArtifacts(planPath, tempDirectory);
    }
  }

  it('names a failed corpus lookup and reports a null count instead of zero', async () => {
    await withMeasureScenario(
      async () => {
        throw new Error('the corpus lookup failed');
      },
      async (tool, planPath) => {
        const result = await tool.handler({
          slice_id: 'measure-slice',
          plan_path: planPath,
        });

        assert.strictEqual(
          result.context.unavailable_reason,
          'corpus_search_failed',
        );
        assert.strictEqual(result.context.token_count, null);
        assert.strictEqual(result.context.token_count_measured, false);
        assert.strictEqual(result.usage.available, false);
        assert.strictEqual(result.usage.context_tokens_delivered, null);
        assert.strictEqual(
          result.usage.unavailable_reason,
          'corpus_search_failed',
        );
      },
    );
  });

  it('names an absent corpus client and reports a null count instead of zero', async () => {
    await withMeasureScenario(null, async (tool, planPath) => {
      const result = await tool.handler({
        slice_id: 'measure-slice',
        plan_path: planPath,
      });

      assert.strictEqual(result.context.unavailable_reason, 'client_unavailable');
      assert.strictEqual(result.context.token_count, null);
    });
  });

  it('names an empty in-scope corpus and reports a null count instead of zero', async () => {
    await withMeasureScenario(
      async () => ({ results: [] }),
      async (tool, planPath) => {
        const result = await tool.handler({
          slice_id: 'measure-slice',
          plan_path: planPath,
        });

        assert.strictEqual(
          result.context.unavailable_reason,
          'no_matching_chunk_in_scope',
        );
        assert.strictEqual(result.context.token_count, null);
      },
    );
  });

  it('keeps a measured zero, nulls an unmeasured count, and prefers the corpus reason', () => {
    const measuredZero = buildDeliveredTokenUsage({
      tokenCount: 0,
      measured: true,
      deliveredSignal: { verdict: 'demonstrated' },
    });

    assert.strictEqual(measuredZero.available, true);
    assert.strictEqual(measuredZero.context_tokens_delivered, 0);

    const unmeasured = buildDeliveredTokenUsage({
      tokenCount: 0,
      measured: false,
      deliveredSignal: { verdict: 'demonstrated' },
    });

    assert.strictEqual(unmeasured.available, false);
    assert.strictEqual(unmeasured.context_tokens_delivered, null);
    assert.strictEqual(
      unmeasured.unavailable_reason,
      'delivered_token_count_unavailable',
    );

    const corpusReason = buildDeliveredTokenUsage({
      tokenCount: 0,
      measured: false,
      deliveredSignal: { verdict: 'demonstrated' },
      contextReason: 'corpus_search_failed',
    });

    assert.strictEqual(corpusReason.unavailable_reason, 'corpus_search_failed');
  });

  it('rejects a free-text corpus reason and keeps a stable reason token', () => {
    const freeTextReason = buildDeliveredTokenUsage({
      tokenCount: 0,
      measured: false,
      deliveredSignal: { verdict: 'demonstrated' },
      contextReason: 'the corpus lookup failed with a network error',
    });

    assert.strictEqual(
      freeTextReason.unavailable_reason,
      'delivered_token_count_unavailable',
    );

    const stableReason = buildDeliveredTokenUsage({
      tokenCount: 0,
      measured: false,
      deliveredSignal: { verdict: 'demonstrated' },
      contextReason: 'corpus_search_failed',
    });

    assert.strictEqual(stableReason.unavailable_reason, 'corpus_search_failed');
  });

  it('exposes the corpus failure reason as a machine-stable token', () => {
    assert.strictEqual(
      toStableReasonToken('corpus_search_failed'),
      'corpus_search_failed',
    );
  });
});
