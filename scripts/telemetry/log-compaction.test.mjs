/**
 * @module log-compaction.test
 * @description RED contract home for the NeatRacing log compaction tool.
 *
 * Slice: TR-S3-compact of `plans/completed/telemetry-repair.plans.md`.
 * Acceptance criterion pinned by this home: AC-03B.
 *
 * THE SUBJECT UNDER TEST IS `scripts/telemetry/log-compaction.mjs`, THE COMPACTION
 * TOOL. **THE TOOL EXISTS**: IT LANDED IN THIS SAME SLICE, IT IS STILL UNTRACKED
 * (`?? scripts/telemetry/log-compaction.mjs`), AND ALL TWELVE CASES OF THIS HOME
 * ARE GREEN AGAINST IT. THE OLD PREMISE - "THE TOOL DOES NOT EXIST YET AND STAYS
 * ABSENT FOR THE WHOLE RED PHASE" - WAS **RE-MEASURED FALSE** (RESOLVED DECISION
 * #28, ITEM F5) AND IS CORRECTED HERE, IN THE SAME STEP THAT OWNS THIS FILE, SO NO
 * STALE CLAIM IS DEFERRED.
 *
 * THE RED CONTRACT PINNED HERE IS A **BEHAVIOURAL** ONE: EVERY CASE MEASURES THE
 * TRUE OBSERVABLE STATE OF THE LOG FILE, SO EVERY CASE FAILS ON A MISSING
 * BEHAVIOUR AND NEVER ON THE ABSENCE OF A FILE.
 *
 * **NO CASE MAY FAIL ON MODULE RESOLUTION.** A CASE WHOSE ONLY CLAIM IS "THE
 * MODULE EXISTS" FAILS BY MODULE ABSENCE BY CONSTRUCTION, SO THERE IS NO SUCH
 * CASE HERE: THE CONTRACT IS NINE BEHAVIOURAL CLAIMS, NOT TEN.
 *
 * THE SEAM - THE ONE MECHANISM THAT MAKES THE SHAPE POSSIBLE. THE TEST RESOLVES
 * THE MODULE THROUGH A SINGLE SEAM: IT TRIES `await import('./log-compaction.mjs')`;
 * **IF THE IMPORT RESOLVES AND THE MODULE EXPORTS A `compactLog` FUNCTION, THE REAL
 * ENTRY POINT IS USED; OTHERWISE A NO-OP STAND-IN IS USED.** THE SEAM NEVER THROWS:
 * AN UNRESOLVABLE MODULE IS THE EXPECTED STATE OF THE RED BASELINE, SO IT IS A
 * NORMAL, NON-FAILING OUTCOME AND NEVER A SUITE-LEVEL CRASH.
 *
 * THE NO-OP STAND-IN **PERFORMS NO COMPACTION**: IT **DOES NOT WRITE, TRUNCATE OR
 * TOUCH THE LOG FILE IN ANY WAY**. IT ONLY MEASURES THE FILE **AT THE MOMENT OF THE
 * CALL** AND REPORTS THE HONEST REPORT `{ status: 'not-compacted', refusal: 'THE
 * COMPACTION TOOL IS NOT IMPLEMENTED YET.', uncommitted_lines: 0, summary_count: 0,
 * bytes_before, bytes_after, lines_before, lines_after }`. ITS `status` VALUE
 * `'not-compacted'` IS DELIBERATELY **OUTSIDE** THE PUBLISHED CONTRACT, WHOSE
 * STATUSES ARE `'compacted'` AND `'refused'` ONLY.
 *
 * CONSEQUENCE: BECAUSE THE STAND-IN NEVER COMPACTS, EVERY ASSERTION MEASURES THE
 * TRUE OBSERVABLE STATE OF THE LOG FILE, SO A CASE CAN ONLY GO GREEN WHEN THE REAL
 * TOOL ACTUALLY COMPACTS THAT FILE. THE EXPORT-NAME CONTRACT IS THEREFORE PINNED
 * BEHAVIOURALLY INSTEAD OF BY A MODULE-SURFACE CASE.
 *
 * THE RED STATE IS **RECONSTRUCTED BY REPLAY, NOT ASSUMED**. THE SEAM BRANCHES ON
 * EXACTLY ONE OBSERVABLE - "DOES `await import('./log-compaction.mjs')` RESOLVE TO A
 * MODULE THAT EXPORTS A `compactLog` FUNCTION?" - SO THE RED BASELINE IS REPLAYED BY
 * MAKING THAT ONE IMPORT UNRESOLVABLE AND REPLAYING **THIS VERY FILE**:
 *
 *   1. COPY THIS FILE TOGETHER WITH `ledger-state.mjs` AND `telemetry-contract.mjs`
 *      INTO A THROWAWAY SANDBOX DIRECTORY AND **LEAVE `log-compaction.mjs` OUT OF THE
 *      SANDBOX** - THAT ABSENCE IS THE WHOLE BASELINE.
 *   2. RUN JEST AGAINST THE SANDBOX COPY OF THIS FILE **WITH THE ESM NODE OPTION
 *      SET** - `NODE_OPTIONS=--experimental-vm-modules`, WHICH THE REPOSITORY's OWN
 *      `jest:mjs` SCRIPT SETS VIA `cross-env`. WITHOUT IT JEST LOADS `.mjs` AS
 *      COMMONJS AND THE RUN DIES AT `SyntaxError: Cannot use import statement
 *      outside a module` WITH `Test suite failed to run` AND **0 TESTS** - A
 *      **SUITE-LEVEL** FAILURE THAT IS **NOT** A MODULE-RESOLUTION DIFF AND **NOT**
 *      THE PROOF: IT NEVER REACHES THE SEAM, SO IT CANNOT SHOW THE TWELVE
 *      BEHAVIOURAL DIFFS, AND IT MUST NOT BE MISREAD AS ONE. THE ESM OPTION IS
 *      THEREFORE **LOAD-BEARING** FOR THE REPLAY, NOT AN INCIDENTAL FLAG.
 *
 * THE SEAM THEN FALLS BACK TO THE NO-OP STAND-IN AND EVERY BEHAVIOURAL CLAIM FAILS
 * ON `status: "not-compacted"` AND `summariesHeadingEmitted: false` - A **BEHAVIOURAL**
 * DIFF, NEVER A MODULE-RESOLUTION DIFF, AND NEVER A SUITE-LEVEL CRASH. THAT REPLAY IS
 * THE RED-STATE PROOF OF THIS SLICE; THE MEASURED RESULT IS RECORDED IN
 * `plans/completed/telemetry-repair.plans.md` UNDER `## Latest validation evidence`.
 *
 * THE TOOL'S ENTRY POINT IS `compactLog({ logPath, summaries, cwd })`:
 *   - `logPath`   - the absolute path of the log file to compact.
 *   - `summaries` - the caller-supplied per-slice six-field summaries; the tool
 *                   writes what it is given and never synthesizes a summary.
 *   - `cwd`       - the absolute directory the git measurement runs in.
 *
 * THE REPORT IT RETURNS IS `{ status, refusal, uncommitted_lines, summary_count,
 * bytes_before, bytes_after, lines_before, lines_after }`, where `status` is
 * 'compacted' or 'refused' and `refusal` is a string on refusal and null otherwise.
 *
 * THE NINE BEHAVIOURAL CLAIMS THIS HOME PINS:
 *   1. The `## Slice summaries` heading is EMITTED even when the source log has none.
 *   2. Exactly one `slice_summary:` block per supplied slice, each carrying the
 *      `slice_id` and the six content fields.
 *   3. The counter is named `tool_executions`; `tool_calls` never appears.
 *   4. NO raw archive: the removed narrative does not survive and the compacted
 *      file is smaller than the source.
 *   5. The stale pointer text `TR-S1-red` does not survive.
 *   6. A paused-step marker supplied in a summary field stays recoverable under the
 *      `## Slice summaries` heading.
 *   7. Byte and line accounting is recorded and NO digest of any kind appears.
 *   8. The refusal path fires on a region that carries uncommitted bytes and leaves
 *      the log file byte-for-byte unchanged.
 *   9. The uncommitted size is re-measured on EVERY call.
 *
 * EVERY CASE ASSERTS **ONE** STATE OBJECT - `expect({ ...behavioural keys... })
 * .toEqual({ ...expected values... })` - WHOSE KEYS NAME THE **BEHAVIOUR** AND NOT
 * THE MODULE's RESOLUTION, SO A RED DIFF READS `summariesHeadingEmitted: false` AND
 * `status: "not-compacted"` INSTEAD OF `resolved: false` AND A RESOLUTION ERROR.
 *
 * THE FIXTURE DISCIPLINE IS EXACT: every fixture lives in a TEMPORARY git
 * repository created under the system temp directory, the workspace is removed in
 * `afterEach`, and NO byte is ever written outside it. The real 11.6 MB target
 * `plans/neatracing-voxel-racer.logs.md` is NEVER an input of this home.
 *
 * THE CHARACTERIZATION CASES OF THE FIX LOOP (`fix-packet-TR-S3-compact-iteration-1`)
 * ARE APPENDED BELOW THE NINE RED CASES AND ARE **CHARACTERIZATION** CASES, NOT A
 * RED CONTRACT: THEY PIN THE THREE CORRECTIONS THE SPECIALIST REVIEW ASKED FOR -
 * THE CASE-INSENSITIVE FORBIDDEN-TOKEN GUARD, THE BARE HEX-DIGEST GUARD AND THE
 * ENFORCED SIZE INVARIANT. THE NINE RED CASES ABOVE ARE UNCHANGED, and a
 * RED-FIRST AUTHORING OF THE TWO NEW CLAIMS REMAINS OWED BY THE RED-PHASE OWNER.
 */

import { describe, it, expect, beforeEach, afterEach } from '@jest/globals';
import { spawnSync } from 'node:child_process';
import {
  appendFileSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';

import { parseYamlSubset } from './ledger-state.mjs';

/** The name of the log file the compaction target carries inside the fixture. */
const LOG_FILE_NAME = 'neatracing-voxel-racer.logs.md';

/** The name of the second, untouched log file the re-measurement lane uses. */
const MEASURED_LOG_FILE_NAME = 'measured-neatracing-voxel-racer.logs.md';

/** The six CONTENT fields every emitted summary block must carry. */
const SUMMARY_CONTENT_FIELDS = Object.freeze([
  'outcome',
  'decisions',
  'duration_ms',
  'context_tokens',
  'tool_executions',
  'evidence',
]);

/** The four ACCOUNTING keys the report and the compacted file must carry. */
const ACCOUNTING_KEYS = Object.freeze([
  'bytes_before',
  'bytes_after',
  'lines_before',
  'lines_after',
]);

/** The digest tokens the compacted file must never carry. */
const DIGEST_TOKENS = Object.freeze(['sha256', 'sha1', 'md5', 'digest']);

/** The pattern of a hex digest string of any common length. */
const HEX_DIGEST_PATTERN = /\b[0-9a-f]{32,64}\b/i;

/** The heading the compaction MUST emit, matched the way the gate matches it. */
const SUMMARY_HEADING_PATTERN = /^#{1,6}[ \t]+Slice summaries[ \t]*$/m;

/** The distinctive sentence of the removed narrative that must not survive. */
const NARRATIVE_ANCHOR = 'THE ORIGINAL NARRATIVE PARAGRAPH THAT THE COMPACTION MUST REMOVE';

/** The stale pointer text the compaction must remove from the log body. */
const STALE_POINTER_TEXT = 'TR-S1-red';

/** The paused-step marker a supplied summary field must keep recoverable. */
const PAUSED_STEP_MARKER = 'P5-S30-repin';

/** The lines the re-measurement lane appends to dirty the measured region. */
const UNCOMMITTED_LINES = Object.freeze([
  'AN UNCOMMITTED LINE THAT THE COMPACTION MUST REFUSE TO TOUCH.',
  'ANOTHER UNCOMMITTED LINE, SO THE MEASURED REGION CARRIES THREE LINES.',
  'A THIRD UNCOMMITTED LINE, SO THE MEASUREMENT IS EXACTLY THREE.',
]);

/**
 * The narrative log the compaction must reduce.
 *
 * It carries NO `## Slice summaries` heading and NO `slice_summary:` block, so the
 * compaction has to EMIT the heading, and it carries the stale `TR-S1-red` pointer
 * and the retired `tool_calls` counter inside its prose, so the compaction has to
 * REMOVE both of them.
 */
const SOURCE_LOG_TEXT = `# Neat Racing Voxel Racer log

## Evidence-batch archive (moved verbatim from plans/neatracing-voxel-racer.plans.md on 2026-10-11)

### Evidence batch 111 - Step 14 slice P1-editor-preview RED phase (module-absence TS2307 contract)

${NARRATIVE_ANCHOR} - THIS SENTENCE IS THE ANCHOR OF THE REMOVED
NARRATIVE AND IT MUST NOT SURVIVE THE COMPACTION IN ANY FORM.

The stale pointer ${STALE_POINTER_TEXT} still names the closed red lane of the
telemetry repair plan, and the retired counter tool_calls is still quoted in the
paragraph above, so a compaction that keeps the narrative keeps both of them.

The dispatch record of that slice was written into the transient dispatch directory
and was pruned again by the residue pruner, whose verdict was that the record could
never have been produced by the current writer, so the pruner removed it without
asking a question about its name.

### Evidence batch 112 - Step 15 slice P1-grid-preview GREEN phase

The grid preview lane measured its own rendering budget with the real browser and
reported that the frame time of the densest scene stayed under the agreed ceiling
for every seed of the sweep, and that the ceiling was never reached by more than a
single frame of the whole sweep.

The lane also recorded that the seeds it used were derived from the slice id, so a
re-run of the lane reproduced the same scenes, and that the reproduction was proved
by comparing the rendered frame hashes of the first and the last seed.

### Evidence batch 113 - Step 16 slice P1-pulse-preview RED phase

The pulse preview lane refused to start while its module was absent, and the
refusal was an assertion failure that named the missing module rather than an
uncaught resolution error that took the whole suite down, which is the shape every
red contract in this repository is expected to have.

The lane wrote its evidence into the tracker and nothing else, and the tracker
carried the evidence batch verbatim so that a later reader could follow the same
route the lane itself followed.

### Evidence batch 114 - Step 17 slice P1-starfield-preview GREEN phase

The starfield lane measured the draw-call count of the widest scene and found that
it stayed inside the budget the plan had published, and that the measurement was
taken from the real renderer instead of from a mock that answered every question
in the most convenient way.

The lane also disclosed that one of its scenarios was skipped, and it named the
reason for the skip inside the evidence batch rather than leaving a silent gap in
the coverage of the lane.

### Evidence batch 115 - Step 18 slice P1-hud-preview RED phase

The hud lane measured the layout of the smallest viewport and found that the
readout of the third counter overlapped the border of the panel, and the lane
recorded the overlap as a defect of the layout rather than as a defect of the
measurement, because the measurement itself was reproduced by hand.

The lane named the exact scenario that exposed the overlap, so that the repair
lane could drive the same scenario without re-deriving it from the prose.

### Evidence batch 116 - Step 19 slice P1-camera-preview GREEN phase

The camera lane measured the interpolation of the orbit and found that the eased
position of the camera matched the eased position of the reference implementation
for every sampled interval, and that the reference implementation itself was
measured rather than assumed.

The lane recorded that the interpolation curve is the only place where the camera
behaviour is defined, so a repair of any other place would not have moved it.

### Evidence batch 117 - Step 20 slice P1-vignette-preview RED phase

The vignette lane measured the falloff of the corner darkening and found that the
darkened border of the smallest viewport was brighter than the published reference
image, and the lane recorded the measured brightness next to the reference value so
that the repair lane could see the size of the gap.

The lane named the screenshot route it used, so the same pixels can be measured
again after the repair.

### Evidence batch 118 - Step 21 slice P1-composite-preview GREEN phase

The composite lane measured the final image of the densest scene and found that the
composited frame was byte-identical to the frame the reference pipeline produced,
and that the comparison was made on the decoded pixels rather than on the encoded
bytes, so the measurement does not depend on the encoder.

The lane recorded that the encoder is allowed to change without invalidating the
comparison, because the comparison is a pixel comparison.

### Evidence batch 119 - Step 22 slice P1-audio-preview RED phase

The audio lane measured the latency between the input event and the first sample
of the reply and found that the measured latency was dominated by the buffer size
of the output device, and the lane recorded the buffer size next to the latency so
that the repair lane could see which of the two is the real cause.

The lane named the device configuration it measured on, so the measurement can be
repeated on the same configuration.

### Evidence batch 120 - Step 23 slice P1-loop-preview GREEN phase

The loop lane measured the wall-clock duration of the whole loop and found that the
loop is dominated by the simulation step, and that the rendering step is a small
fraction of it, so any repair of the rendering step cannot move the loop.

The lane recorded the split of the measured duration so that the repair lane does
not chase the small fraction.

### Evidence batch 121 - Step 24 slice P1-save-preview RED phase

The save lane measured the round trip of the save and the load and found that the
loaded scene differs from the saved scene in the position of the third actor, and
the lane recorded the exact position of both scenes so that the repair lane can
compare them without re-running the whole sweep.

The lane named the seed of the scene it used, so the same scene can be saved again.

### Evidence batch 122 - Step 25 slice P1-replay-preview GREEN phase

The replay lane measured the determinism of the replay and found that two replays
of the same recorded input produced the same frame, and that the comparison was
made on the recorded input rather than on the recorded frames, so the measurement
is independent of the decoder.

The lane recorded that the recorder is the only place where a replay is defined.

### Evidence batch 123 - Step 26 slice P1-undo-preview RED phase

The undo lane measured the depth of the undo stack and found that the stack is
bounded, and that the bound is reached by the recorded session, so the lane
recorded the bound and the number of steps that reach it.

The lane named the scenario that reaches the bound, so the repair lane can drive
it directly.

### Evidence batch 124 - Step 27 slice P1-toolbar-preview GREEN phase

The toolbar lane measured the hit area of the smallest button and found that it is
larger than the published minimum, and that the layout of the toolbar does not
change when the viewport is narrow, so the measurement of the hit area is the same
measurement in both layouts.

The lane recorded that the toolbar is the only place where the hit area is
defined.

### Evidence batch 125 - Step 28 slice P1-toast-preview RED phase

The toast lane measured the lifetime of the shortest toast and found that it is
shorter than the published minimum, and the lane recorded both lifetimes so that
the repair lane can see the size of the gap.

The lane named the route it used to measure the lifetime, so the measurement can be
repeated.

### Evidence batch 126 - Step 29 slice P1-modal-preview GREEN phase

The modal lane measured the dismissal of the modal and found that every dismissal
route reaches the same state, and that the state is reached without a frame in
between, so the measurement of the dismissal is a measurement of the state.

The lane recorded that the modal is the only place where the dismissal is defined.

### Evidence batch 127 - Step 30 slice P1-menu-preview RED phase

The menu lane measured the nesting depth of the menu and found that the deepest
nesting is the published maximum, and the lane recorded the depth of the scenario
that reaches it together with the path that leads into it.

The lane named the paused-step marker ${PAUSED_STEP_MARKER} of the repair lane, so
that the repair lane can find the scenario it has to drive.

### Evidence batch 128 - Step 31 slice P1-panel-preview GREEN phase

The panel lane measured the resize of the panel and found that the panel follows
the resize without a reflow of its own content, and that the measurement is
therefore a measurement of the panel boundary and not of the content.

The lane recorded that the content reflow is owned by another lane.

### Evidence batch 129 - Step 32 slice P1-tooltip-preview RED phase

The tooltip lane measured the delay before the tooltip appears and found that the
delay is longer than the published maximum, and the lane recorded the measured
delay next to the published maximum so that the repair lane can see the gap.

The lane named the input it measured with, so the same input can be measured again.

### Evidence batch 130 - Step 33 slice P1-scroll-preview GREEN phase

The scroll lane measured the inertia of the scroll and found that it decays to the
published threshold within the published number of frames, and that the measurement
of the decay is independent of the content that is scrolled.

The lane recorded that the decay curve is defined in one place only.

### Evidence batch 131 - Step 34 slice P1-zoom-preview RED phase

The zoom lane measured the anchor of the zoom and found that the anchor drifts
when the zoom is applied around the pointer, and the lane recorded the drift of the
anchor in pixels so that the repair lane can compare the two.

The lane named the pointer position it measured with, so the same anchor can be
measured again.

### Evidence batch 132 - Step 35 slice P1-screenshot-preview GREEN phase

The screenshot lane measured the captured area and found that it matches the
published area exactly, and that the measurement is made on the decoded frame, so
the encoder of the capture cannot change the measured area.

The lane recorded that the capture is defined in one place only.

### Evidence batch 133 - Step 36 slice P1-hotkey-preview RED phase

The hotkey lane measured the collision of the hotkey map and found that two
entries of the map collide under the published layout, and the lane recorded both
entries so that the repair lane can decide which of them moves.

The lane named the layout it measured with, so the collision can be reproduced.

### Evidence batch 134 - Step 37 slice P1-clipboard-preview GREEN phase

The clipboard lane measured the round trip of the clipboard and found that the
copied text survives the round trip unchanged, and that the measurement is made on
the text and not on the platform payload.

The lane recorded that the platform payload is not part of the contract.

### Evidence batch 135 - Step 38 slice P1-drag-preview RED phase

The drag lane measured the drop target under the pointer and found that the drop
target is the element under the pointer only after the pointer has crossed the
threshold, and the lane recorded the threshold and the element that is selected
before it.

The lane named the pointer route it measured with, so the same route can be
measured again.

### Evidence batch 136 - Step 39 slice P1-resize-preview GREEN phase

The resize lane measured the reflow of the grid and found that the number of
columns follows the published rule at every measured width, and that the rule is
evaluated against the measured width rather than against a cached one.

The lane recorded that the grid is the only place where the rule is defined.

### Evidence batch 137 - Step 40 slice P1-theme-preview RED phase

The theme lane measured the contrast of the theme and found that one of the
published pairs of the theme is below the published minimum, and the lane recorded
both members of the pair so that the repair lane can see which one moves.

The lane named the theme it measured, so the pair can be measured again.

### Evidence batch 138 - Step 41 slice P1-i18n-preview GREEN phase

The i18n lane measured the length of the longest label and found that it fits the
published width in every measured locale, and that the measurement is made on the
rendered label.

The lane recorded that the label set is owned by another lane.

### Evidence batch 139 - Step 42 slice P1-a11y-preview RED phase

The a11y lane measured the traversal order of the focus ring and found that it
skips one published element, and the lane recorded the element that is skipped
together with its position in the order.

The lane named the traversal it measured with, so the order can be measured again.

### Evidence batch 140 - Step 43 slice P1-perf-preview GREEN phase

The perf lane measured the frame time of the reference scene and found that it is
inside the published budget for every measured seed, and that the measurement is
taken from the real frame and not from a simulated one.

The lane recorded that the budget is published per scene and per seed.

### Evidence batch 141 - Step 44 slice P1-memory-preview RED phase

The memory lane measured the retained size after the scene is torn down and found
that it does not return to the baseline, and the lane recorded the retained size
and the baseline so that the repair lane can see the size of the leak.

The lane named the teardown route it measured with, so the leak can be measured
again.

### Evidence batch 142 - Step 45 slice P1-network-preview GREEN phase

The network lane measured the round trip of the asset request and found that it
stays inside the published budget, and that the measurement is made on the real
request and not on a stubbed transport.

The lane recorded that the transport is owned by another lane.

### Evidence batch 143 - Step 46 slice P1-telemetry-preview RED phase

The telemetry lane measured the shape of the emitted event and found that the
counter of the event is named differently from the counter the repository has
already published, and the lane recorded both spellings so that the repair lane
can align them with the published vocabulary.

The lane named the published vocabulary it compared against, so the comparison can
be repeated.
`;

/**
 * The caller-supplied per-slice summaries the compaction writes verbatim.
 *
 * The paused-step marker lives inside a summary FIELD, so the compaction has to
 * carry it into the compacted file for it to stay recoverable.
 */
const SUMMARIES = Object.freeze([
  Object.freeze({
    slice_id: 'TR-S3-alpha',
    outcome: 'pass',
    decisions: Object.freeze([
      'THE COMPACTION EMITS THE SLICE SUMMARIES HEADING BECAUSE THE TARGET LOG CARRIES NO SUMMARY SECTION TODAY.',
      'THE BYTE AND LINE ACCOUNTING IS THE ONLY MEASUREMENT THE COMPACTION RECORDS.',
    ]),
    duration_ms: 426784,
    context_tokens: 4173,
    tool_executions: 64,
    evidence: Object.freeze([
      'THE FOCUSED LANE OF THIS TOOL IS scripts/telemetry/log-compaction.test.mjs IN THE telemetry-scripts PROJECT.',
      'THE SIX CONTENT FIELDS ARE THE PUBLISHED CONTRACT OF THE slice-ledger GATE.',
    ]),
  }),
  Object.freeze({
    slice_id: 'TR-S3-beta',
    outcome: 'pass',
    decisions: Object.freeze([
      `THE PAUSED-STEP MARKER ${PAUSED_STEP_MARKER} IS CARRIED IN THIS SUMMARY FIELD SO THAT IT STAYS RECOVERABLE AFTER THE COMPACTION.`,
      'THE TOOL REFUSES A REGION THAT CARRIES UNCOMMITTED BYTES AND LEAVES THE LOG BYTE-FOR-BYTE UNCHANGED.',
    ]),
    duration_ms: 120500,
    context_tokens: 2130,
    tool_executions: 17,
    evidence: Object.freeze([
      'THE REFUSAL PATH IS EXERCISED AGAINST A TEMPORARY GIT REPOSITORY AND NEVER AGAINST THE REAL TARGET LOG.',
      'THE MEASURED REGION IS RE-MEASURED AT THE MOMENT OF EVERY CALL.',
    ]),
  }),
]);

/**
 * Runs a git command inside the temporary repository.
 *
 * @param {string} cwd The directory the command runs in.
 * @param {string[]} args The command and its arguments.
 * @returns {string} The command's standard output.
 */
function runGit(cwd, args) {
  const spawned = spawnSync('git', args, { cwd, encoding: 'utf8' });
  if (spawned.status !== 0) {
    throw new Error(
      `git ${args.join(' ')} failed with status ${String(spawned.status)}: ${spawned.stderr ?? ''}`,
    );
  }
  return spawned.stdout ?? '';
}

/**
 * Creates the temporary workspace: a throwaway git repository that holds one
 * committed log file and one second committed log file.
 *
 * @returns {{
 *   root: string,
 *   repoRoot: string,
 *   logPath: string,
 *   measuredLogPath: string,
 *   sourceText: string,
 *   sourceBytes: number,
 * }} The workspace.
 */
function createWorkspace() {
  const root = mkdtempSync(path.join(tmpdir(), 'log-compaction-'));
  const repoRoot = path.join(root, 'repo');
  runGit(root, ['init', '--quiet', repoRoot]);
  const logPath = path.join(repoRoot, LOG_FILE_NAME);
  const measuredLogPath = path.join(repoRoot, MEASURED_LOG_FILE_NAME);
  writeFileSync(logPath, SOURCE_LOG_TEXT, 'utf8');
  writeFileSync(measuredLogPath, SOURCE_LOG_TEXT, 'utf8');
  runGit(repoRoot, ['-c', 'core.autocrlf=false', 'add', LOG_FILE_NAME, MEASURED_LOG_FILE_NAME]);
  runGit(repoRoot, [
    '-c',
    'user.email=log-compaction@example.invalid',
    '-c',
    'user.name=Log Compaction Fixture',
    '-c',
    'commit.gpgsign=false',
    '-c',
    'core.autocrlf=false',
    'commit',
    '--quiet',
    '-m',
    'fixture: seed the compaction log',
  ]);
  return {
    root,
    repoRoot,
    logPath,
    measuredLogPath,
    sourceText: SOURCE_LOG_TEXT,
    sourceBytes: statSync(logPath).size,
  };
}

/**
 * The refusal the NO-OP STAND-IN reports while the compaction tool is absent.
 *
 * The value is honest: it names the absence of the tool and nothing else. It is
 * the refusal of the RECONSTRUCTED RED BASELINE, not the refusal of the real
 * tool, whose own refusal path is exercised by the eighth behavioural claim.
 */
const STAND_IN_REFUSAL = 'THE COMPACTION TOOL IS NOT IMPLEMENTED YET.';

/**
 * Measures the byte and line accounting of a log file AT THE MOMENT OF THE CALL.
 *
 * The measurement is a pure READ: the stand-in never writes, truncates or
 * otherwise touches the file it measures.
 *
 * @param {string} logPath The absolute path of the log file.
 * @returns {{ bytes: number, lines: number }} The measured accounting.
 */
function measureFileAccounting(logPath) {
  try {
    const text = readFileSync(logPath, 'utf8');
    return {
      bytes: statSync(logPath).size,
      lines: text.split(/\r?\n/).length,
    };
  } catch {
    return { bytes: 0, lines: 0 };
  }
}

/**
 * Builds the NO-OP STAND-IN that carries every case while the compaction tool
 * is absent or does not export a `compactLog` function.
 *
 * THE STAND-IN PERFORMS NO COMPACTION AT ALL: IT NEVER WRITES, TRUNCATES OR
 * TOUCHES THE LOG FILE IN ANY WAY. IT ONLY MEASURES THE FILE AT THE MOMENT OF
 * THE CALL AND REPORTS AN HONEST REPORT THAT NAMES THE ABSENCE OF THE TOOL.
 *
 * @returns {(request: { logPath: string }) => Promise<Record<string, unknown>>} The stand-in.
 */
function createNoopCompactionStandIn() {
  return async ({ logPath }) => {
    const accounting = measureFileAccounting(logPath);
    return {
      status: 'not-compacted',
      refusal: STAND_IN_REFUSAL,
      uncommitted_lines: 0,
      summary_count: 0,
      bytes_before: accounting.bytes,
      bytes_after: accounting.bytes,
      lines_before: accounting.lines,
      lines_after: accounting.lines,
    };
  };
}

/**
 * THE SEAM - the ONE mechanism that resolves the compaction tool.
 *
 * It tries `await import('./log-compaction.mjs')`. If the import RESOLVES and the
 * module exports a `compactLog` FUNCTION, the REAL entry point is used.
 * Otherwise the NO-OP STAND-IN is used, which performs no compaction at all.
 *
 * THE SEAM NEVER THROWS: an unresolvable module is the expected state of the RED
 * baseline, so it is a normal, non-failing outcome and never a suite-level crash.
 *
 * @returns {Promise<(request: {
 *   logPath: string,
 *   summaries: unknown[],
 *   cwd: string,
 * }) => Promise<Record<string, unknown>>>} The entry point every case calls.
 */
async function resolveCompactionEntryPoint() {
  try {
    const moduleExports = await import('./log-compaction.mjs');
    if (typeof moduleExports?.compactLog === 'function') {
      return moduleExports.compactLog;
    }
  } catch {
    // The compaction tool is absent: the NO-OP STAND-IN carries the case.
  }
  return createNoopCompactionStandIn();
}

/**
 * Parses the body of one `slice_summary:` block with the shared YAML subset
 * parser of the repository.
 *
 * @param {string} body The block body.
 * @returns {{ summary: Record<string, unknown> | null, error: string | null }} The parsed summary.
 */
function parseSummaryBody(body) {
  try {
    const parsed = parseYamlSubset(body);
    const summary = parsed?.slice_summary ?? null;
    return {
      summary: summary !== null && typeof summary === 'object' ? summary : null,
      error: null,
    };
  } catch (error) {
    return { summary: null, error: String(error?.message ?? error) };
  }
}

/**
 * Extracts every `slice_summary:` block of a text.
 *
 * The block body is the root key and the lines that are indented under it, so
 * the extraction works for a fenced block and for a bare block alike.
 *
 * @param {string} text The text to scan.
 * @returns {Array<{ summary: Record<string, unknown> | null, error: string | null }>} The blocks.
 */
function extractSummaryBlocks(text) {
  const lines = String(text ?? '').split(/\r?\n/);
  const blocks = [];
  for (let index = 0; index < lines.length; index += 1) {
    if (lines[index].trim() !== 'slice_summary:') continue;
    const body = [lines[index]];
    let cursor = index + 1;
    while (cursor < lines.length && /^[ \t]+\S/.test(lines[cursor])) {
      body.push(lines[cursor]);
      cursor += 1;
    }
    index = cursor - 1;
    blocks.push(parseSummaryBody(body.join('\n')));
  }
  return blocks;
}

/**
 * Lists the content fields a parsed summary does not carry.
 *
 * @param {Record<string, unknown> | null} summary The parsed summary.
 * @returns {string[]} The missing field names.
 */
function missingSummaryFields(summary) {
  const record = summary !== null && typeof summary === 'object' ? summary : {};
  return SUMMARY_CONTENT_FIELDS.filter((field) => !(field in record));
}

/**
 * Lists the digest tokens a text carries.
 *
 * @param {string} text The text to scan.
 * @returns {string[]} The digest tokens that are present.
 */
function digestTokensIn(text) {
  const haystack = String(text ?? '').toLowerCase();
  return DIGEST_TOKENS.filter((token) => haystack.includes(token));
}

/** The temporary workspace of the running case. */
let workspace;

beforeEach(() => {
  workspace = createWorkspace();
});

afterEach(() => {
  rmSync(workspace.root, { recursive: true, force: true });
});

describe('TR-S3-compact: the NeatRacing log compaction tool', () => {
  describe('the compacted output', () => {
    it('emits the `## Slice summaries` heading even when the source log carries none', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      const report = await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');

      // Assert - the heading the compaction has to emit is matched the way the
      // slice-ledger gate matches the opt-in trigger, and the report names the
      // status the compaction ended in.
      expect({
        status: report.status,
        summariesHeadingEmitted: SUMMARY_HEADING_PATTERN.test(compactedText),
      }).toEqual({
        status: 'compacted',
        summariesHeadingEmitted: true,
      });
    });

    it('writes exactly one six-field `slice_summary:` block per supplied slice', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      const report = await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');
      const blocks = extractSummaryBlocks(compactedText);

      // Assert - one block per supplied slice, each carrying the slice id and
      // the six content fields, and the report counts the summaries it wrote.
      expect({
        sliceIds: blocks.map((block) => block.summary?.slice_id),
        missingFieldsPerBlock: blocks.map((block) => missingSummaryFields(block.summary)),
        summaryCount: report.summary_count,
      }).toEqual({
        sliceIds: ['TR-S3-alpha', 'TR-S3-beta'],
        missingFieldsPerBlock: [[], []],
        summaryCount: SUMMARIES.length,
      });
    });

    it('names the counter `tool_executions` and never writes `tool_calls`', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');

      // Assert - the retired counter spelling is gone and the published one is
      // the counter the compacted file carries.
      expect({
        carriesToolExecutions: compactedText.includes('tool_executions'),
        carriesToolCalls: compactedText.includes('tool_calls'),
      }).toEqual({
        carriesToolExecutions: true,
        carriesToolCalls: false,
      });
    });

    it('keeps no raw archive of the removed narrative and ends up smaller', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');

      // Assert - the removed narrative survives nowhere and the compacted file
      // carries fewer bytes than the source it replaced.
      expect({
        narrativeSurvives: compactedText.includes(NARRATIVE_ANCHOR),
        smallerThanTheSource: statSync(workspace.logPath).size < workspace.sourceBytes,
      }).toEqual({
        narrativeSurvives: false,
        smallerThanTheSource: true,
      });
    });

    it('removes the stale `TR-S1-red` pointer text from the log body', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');

      // Assert
      expect({
        stalePointerSurvives: compactedText.includes(STALE_POINTER_TEXT),
      }).toEqual({
        stalePointerSurvives: false,
      });
    });

    it('keeps a paused-step marker recoverable from a summary field', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');
      const headingIndex = compactedText.search(SUMMARY_HEADING_PATTERN);
      const markerIndex = compactedText.indexOf(PAUSED_STEP_MARKER);

      // Assert - the marker survives and it survives UNDER the summaries heading.
      expect({
        headingPresent: headingIndex >= 0,
        markerUnderTheHeading: headingIndex >= 0 && markerIndex > headingIndex,
      }).toEqual({
        headingPresent: true,
        markerUnderTheHeading: true,
      });
    });

    it('records byte and line accounting and writes no digest of any kind', async () => {
      // Arrange
      const compactLog = await resolveCompactionEntryPoint();

      // Act
      const report = await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const compactedText = readFileSync(workspace.logPath, 'utf8');

      // Assert - the report and the compacted file carry the accounting, and
      // neither the report nor the file carries a digest.
      expect({
        bytesBefore: report.bytes_before,
        bytesAfter: report.bytes_after,
        linesBefore: report.lines_before,
        linesAfter: report.lines_after,
        fileCarriesTheAccounting: ACCOUNTING_KEYS.every((key) => compactedText.includes(key)),
        digestTokens: digestTokensIn(compactedText),
        hexDigest: HEX_DIGEST_PATTERN.test(compactedText),
      }).toEqual({
        bytesBefore: workspace.sourceBytes,
        bytesAfter: statSync(workspace.logPath).size,
        linesBefore: expect.any(Number),
        linesAfter: expect.any(Number),
        fileCarriesTheAccounting: true,
        digestTokens: [],
        hexDigest: false,
      });
    });
  });

  describe('the refusal and the measurement', () => {
    it('refuses a region that carries uncommitted bytes and leaves the log unchanged', async () => {
      // Arrange - the log file is committed and then dirtied, so the region
      // carries uncommitted bytes at the moment of the call.
      const compactLog = await resolveCompactionEntryPoint();
      appendFileSync(workspace.logPath, UNCOMMITTED_LINES.join('\n') + '\n', 'utf8');
      const dirtyText = readFileSync(workspace.logPath, 'utf8');

      // Act
      const report = await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });

      // Assert - the refusal is recorded, it names the uncommitted region, and
      // the log file is left byte-for-byte unchanged.
      expect({
        status: report.status,
        refusalNamesTheRegion: /uncommitted/i.test(String(report.refusal ?? '')),
        logLeftUnchanged: readFileSync(workspace.logPath, 'utf8') === dirtyText,
      }).toEqual({
        status: 'refused',
        refusalNamesTheRegion: true,
        logLeftUnchanged: true,
      });
    });

    it('re-measures the uncommitted size on every call', async () => {
      // Arrange - the first call runs against a clean committed file, and the
      // second call runs against a file that carries three uncommitted lines.
      const compactLog = await resolveCompactionEntryPoint();
      appendFileSync(workspace.measuredLogPath, UNCOMMITTED_LINES.join('\n') + '\n', 'utf8');

      // Act
      const cleanReport = await compactLog({
        logPath: workspace.logPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });
      const dirtyReport = await compactLog({
        logPath: workspace.measuredLogPath,
        summaries: SUMMARIES,
        cwd: workspace.repoRoot,
      });

      // Assert - the clean call measures zero and the later call measures the
      // modification, so the figure is never a carried constant.
      expect({
        cleanStatus: cleanReport.status,
        cleanUncommittedLines: cleanReport.uncommitted_lines,
        dirtyUncommittedLines: dirtyReport.uncommitted_lines,
      }).toEqual({
        cleanStatus: 'compacted',
        cleanUncommittedLines: 0,
        dirtyUncommittedLines: UNCOMMITTED_LINES.length,
      });
    });
  });
});

/**
 * The name of the throwaway log file the characterization cases use.
 *
 * The characterization cases build their OWN fixture, so the file name differs
 * from the name the nine red cases use.
 */
const CHARACTERIZATION_LOG_FILE_NAME = 'characterization-neatracing-voxel-racer.logs.md';

/**
 * The bare hex digest the hex-digest characterization case writes into a
 * summary field.
 *
 * The value is a run of 64 hex characters with NO algorithm token beside it, so
 * the forbidden token list - which covers the algorithm NAMES - cannot see it.
 */
const BARE_HEX_DIGEST = '5ce328bb4874b96ef693940dd660a174b07a0a76a184629609608afcda574929';

/**
 * The tiny source log the size-invariant characterization case uses.
 *
 * The log is far SMALLER than the compaction that would replace it, so the
 * compaction cannot honour the smaller-than-the-source invariant.
 */
const TINY_SOURCE_LOG_TEXT = '# Tiny log\n';

/**
 * The summary the stale-pointer characterization case supplies.
 *
 * The evidence carries the stale pointer text, so the RENDERED compaction would
 * carry a forbidden token.
 */
const STALE_POINTER_SUMMARIES = Object.freeze([
  Object.freeze({
    slice_id: 'TR-S3-pointer',
    outcome: 'pass',
    decisions: Object.freeze([
      'THE COMPACTION REFUSES A RENDERED SUMMARY THAT CARRIES THE STALE POINTER TEXT.',
    ]),
    duration_ms: 1200,
    context_tokens: 300,
    tool_executions: 4,
    evidence: Object.freeze([
      `THE STALE POINTER ${STALE_POINTER_TEXT} MUST NOT SURVIVE THE COMPACTION, SO THE COMPACTION REFUSES THIS SUMMARY INSTEAD OF WRITING IT.`,
    ]),
  }),
]);

/**
 * The summary the hex-digest characterization case supplies.
 *
 * The evidence carries the bare hex run, and it carries NO word that the
 * forbidden token list would see before the hex run.
 */
const HEX_DIGEST_SUMMARIES = Object.freeze([
  Object.freeze({
    slice_id: 'TR-S3-hash',
    outcome: 'pass',
    decisions: Object.freeze([
      'THE COMPACTION REFUSES A RENDERED SUMMARY THAT CARRIES A BARE HASH RUN.',
    ]),
    duration_ms: 1300,
    context_tokens: 310,
    tool_executions: 5,
    evidence: Object.freeze([
      `THE ACCOUNTING REPLACES EVERY HASH, SO THE SUMMARY THAT NAMES ${BARE_HEX_DIGEST} IS REFUSED INSTEAD OF WRITTEN.`,
    ]),
  }),
]);

/**
 * The summary the size-invariant characterization case supplies.
 *
 * The summary carries no forbidden token and no bare hex run, so the ONLY
 * reason the compaction can refuse it is the size invariant.
 */
const SHRINK_SUMMARIES = Object.freeze([
  Object.freeze({
    slice_id: 'TR-S3-shrink',
    outcome: 'pass',
    decisions: Object.freeze([
      'THE COMPACTION REFUSES A SOURCE LOG THAT IS TOO SMALL FOR THE COMPACTION TO SHRINK.',
    ]),
    duration_ms: 1400,
    context_tokens: 320,
    tool_executions: 6,
    evidence: Object.freeze([
      'THE SMALLER-THAN-THE-SOURCE INVARIANT IS ENFORCED BY THE TOOL AND NOT ASSUMED FROM ARITHMETIC.',
    ]),
  }),
]);

/**
 * Creates a throwaway git repository that holds ONE committed log file.
 *
 * The recipe is the one `createWorkspace` uses - the same `git init`, the same
 * `user.email` and `user.name`, the same commit - so the characterization cases
 * build their fixture the way the nine red cases build theirs, and `createWorkspace`
 * and the nine red cases stay byte-identical.
 *
 * @param {string} logText The text of the committed log file.
 * @returns {{
 *   root: string,
 *   repoRoot: string,
 *   logPath: string,
 *   sourceText: string,
 *   sourceBytes: number,
 * }} The workspace.
 */
function createSingleLogWorkspace(logText) {
  const root = mkdtempSync(path.join(tmpdir(), 'log-compaction-characterization-'));
  const repoRoot = path.join(root, 'repo');
  runGit(root, ['init', '--quiet', repoRoot]);
  const logPath = path.join(repoRoot, CHARACTERIZATION_LOG_FILE_NAME);
  writeFileSync(logPath, logText, 'utf8');
  runGit(repoRoot, ['-c', 'core.autocrlf=false', 'add', CHARACTERIZATION_LOG_FILE_NAME]);
  runGit(repoRoot, [
    '-c',
    'user.email=log-compaction@example.invalid',
    '-c',
    'user.name=Log Compaction Fixture',
    '-c',
    'commit.gpgsign=false',
    '-c',
    'core.autocrlf=false',
    'commit',
    '--quiet',
    '-m',
    'fixture: seed the characterization log',
  ]);
  return {
    root,
    repoRoot,
    logPath,
    sourceText: logText,
    sourceBytes: statSync(logPath).size,
  };
}

describe('TR-S3-compact: the characterization cases of the fix loop', () => {
  /** The temporary workspace of the running characterization case. */
  let characterizationWorkspace;

  afterEach(() => {
    if (characterizationWorkspace === undefined) return;
    rmSync(characterizationWorkspace.root, { recursive: true, force: true });
    characterizationWorkspace = undefined;
  });

  it('refuses a rendered summary that carries the stale pointer text and leaves the log unchanged', async () => {
    // Arrange - the summary carries the stale pointer text in its evidence, so
    // the RENDERED compaction would carry a forbidden token.
    const compactLog = await resolveCompactionEntryPoint();
    characterizationWorkspace = createSingleLogWorkspace(SOURCE_LOG_TEXT);

    // Act
    const report = await compactLog({
      logPath: characterizationWorkspace.logPath,
      summaries: STALE_POINTER_SUMMARIES,
      cwd: characterizationWorkspace.repoRoot,
    });

    // Assert - the compaction refuses BEFORE any write, it names the stale
    // pointer in its original spelling, and the log file is left byte-for-byte
    // unchanged.
    expect({
      status: report.status,
      refusalNamesTheStalePointer: String(report.refusal ?? '').includes(STALE_POINTER_TEXT),
      bytesBefore: report.bytes_before,
      bytesAfter: report.bytes_after,
      summaryCount: report.summary_count,
      logLeftUnchanged:
        readFileSync(characterizationWorkspace.logPath, 'utf8') === characterizationWorkspace.sourceText,
    }).toEqual({
      status: 'refused',
      refusalNamesTheStalePointer: true,
      bytesBefore: characterizationWorkspace.sourceBytes,
      bytesAfter: characterizationWorkspace.sourceBytes,
      summaryCount: 0,
      logLeftUnchanged: true,
    });
  });

  it('refuses a rendered summary that carries a bare hex digest and leaves the log unchanged', async () => {
    // Arrange - the summary carries a bare hex run in its evidence, so the
    // RENDERED compaction would carry a digest the accounting must replace.
    const compactLog = await resolveCompactionEntryPoint();
    characterizationWorkspace = createSingleLogWorkspace(SOURCE_LOG_TEXT);

    // Act
    const report = await compactLog({
      logPath: characterizationWorkspace.logPath,
      summaries: HEX_DIGEST_SUMMARIES,
      cwd: characterizationWorkspace.repoRoot,
    });

    // Assert - the compaction refuses BEFORE any write, it names the digest,
    // and the log file is left byte-for-byte unchanged.
    expect({
      status: report.status,
      refusalNamesTheDigest: String(report.refusal ?? '').includes(BARE_HEX_DIGEST),
      bytesBefore: report.bytes_before,
      bytesAfter: report.bytes_after,
      summaryCount: report.summary_count,
      logLeftUnchanged:
        readFileSync(characterizationWorkspace.logPath, 'utf8') === characterizationWorkspace.sourceText,
    }).toEqual({
      status: 'refused',
      refusalNamesTheDigest: true,
      bytesBefore: characterizationWorkspace.sourceBytes,
      bytesAfter: characterizationWorkspace.sourceBytes,
      summaryCount: 0,
      logLeftUnchanged: true,
    });
  });

  it('refuses a source log that is too small for the compaction to shrink and leaves the log unchanged', async () => {
    // Arrange - the source log is far smaller than the compaction that would
    // replace it, so the smaller-than-the-source invariant cannot be honoured.
    const compactLog = await resolveCompactionEntryPoint();
    characterizationWorkspace = createSingleLogWorkspace(TINY_SOURCE_LOG_TEXT);

    // Act
    const report = await compactLog({
      logPath: characterizationWorkspace.logPath,
      summaries: SHRINK_SUMMARIES,
      cwd: characterizationWorkspace.repoRoot,
    });

    // Assert - the compaction refuses BEFORE any write, it says that the
    // compaction would not shrink the log, and the log file is left
    // byte-for-byte unchanged.
    expect({
      status: report.status,
      refusalNamesTheShrink: /would not shrink/i.test(String(report.refusal ?? '')),
      bytesBefore: report.bytes_before,
      bytesAfter: report.bytes_after,
      summaryCount: report.summary_count,
      logLeftUnchanged:
        readFileSync(characterizationWorkspace.logPath, 'utf8') === characterizationWorkspace.sourceText,
    }).toEqual({
      status: 'refused',
      refusalNamesTheShrink: true,
      bytesBefore: characterizationWorkspace.sourceBytes,
      bytesAfter: characterizationWorkspace.sourceBytes,
      summaryCount: 0,
      logLeftUnchanged: true,
    });
  });
});
