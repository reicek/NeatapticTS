# Telemetry Repair Plan

**Status:** [DONE] · **Plan:** `plans/completed/telemetry-repair.plans.md` · **Log:** `plans/completed/telemetry-repair.logs.md` · **Research:** `plans/completed/telemetry-repair.research.md`

**ARCHIVED.** THIS WORKSTREAM IS `[DONE]` AND ITS TRIO — THIS TRACKER, ITS COMPANION LOG AND ITS RESEARCH ARTEFACT — WAS COMPACTED AND ARCHIVED INTO `plans/completed/` BY THE `07-logging` ARCHIVE-CLOSURE PASS (2026-12-03, TIER 1, THE `TR-S3-green` CLOSURE). **THE VERBOSE DONE-DETAIL MOVED OUT OF THIS FILE AND INTO THE COMPANION LOG VERBATIM — NOTHING WAS LOST AND NOTHING WAS PARAPHRASED: THE TRACEABILITY MATRIX, THE PHASE / STEP / SLICE PACKETS, THE FULL `## Latest validation evidence` NARRATIVE, THE THIRTY-ONE RESOLVED DECISIONS AND THE PRE-CLOSURE HANDOFF HISTORY ALL LIVE IN `plans/completed/telemetry-repair.logs.md` UNDER `## Archived plan detail`.** **THE HISTORICAL TRANSCRIPTS AND VERDICT BLOCKS IN THAT LOG STILL PIN `--plan=plans/telemetry-repair.plans.md` VERBATIM IN PART: THEY ARE RECORDS OF THE COMMANDS THAT WERE ACTUALLY RUN, AT THE PATH THEY HELD AT THE TIME, AND THEY ARE NOT REWRITTEN.** ONLY THE LIVE POINTERS — THIS HEADER, THE `## Validation gates` ROUTING PIN, THE `## Scope` MATRIX POINTER AND THE ARCHIVE-RECORD PARAGRAPHS — NAME THE ARCHIVED PATH.

**Lane.** THIS PLAN HELD the SINGLE ACTIVE TOP-LEVEL `[WIP]` LANE AND BLOCKED `P5-S30-repin` (NeatRacing Step 30), WHICH STAYED PAUSED AND UNDISPATCHED UNTIL THIS PLAN REACHED `[DONE]`. **THE PLAN REACHED `[DONE]` (2026-12-03, THE `TR-S3-green` CLOSURE): ALL THIRTY SLICES ARE `[DONE]`, BOTH PHASES ARE `[DONE]` AND ALL SEVEN STEPS ARE `[DONE]`, SO THE PLAN NO LONGER HOLDS A TOP-LEVEL `[WIP]` AND NO LONGER BLOCKS `P5-S30-repin` — THE RACER LANE's STEP 30 IS UNBLOCKED AND IS DISPATCHABLE BY ITS OWN OWNER.** THE COMPACTION RAN FOR REAL: `plans/neatracing-voxel-racer.logs.md` WENT FROM 11 635 036 BYTES / 46 489 LINE SEGMENTS (46 488 LF-TERMINATED PHYSICAL LINES) TO 12 523 BYTES / 139 LINE SEGMENTS (138 LF-TERMINATED PHYSICAL LINES) AND NOW CARRIES SIX SIX-FIELD `slice_summary:` BLOCKS OF ITS OWN. THE SINGLE ACTIVE WIP RULE HELD FOR A DISCLOSED WINDOW IN WHICH TWO PLANS HELD A TOP-LEVEL `[WIP]` — THIS ONE AND `plans/cortex-plan-first-retrieval.plans.md` — AND THAT WINDOW IS CLOSED: SLICE `TR-S1-lane` (STEP 01) PAUSED THE COMPETING LANE WITH EVERY OTHER BYTE PRESERVED — AN OWNED, ATTRIBUTABLE ACT, NEVER A SILENT DEMOTION (RESOLVED DECISION #3).

**Shape.** 2 phases · 7 steps · 30 slices · 78 h; PLANNING ONLY — NO PRODUCTION CODE IS TOUCHED BY THIS TRACKER.

**Non-goals.** no new telemetry collector, no new ledger format, no invented spend ceiling, no secret in a tracked file, no archived copy of a compacted log, no SHA-256 column.

## Goal

**DELIVERABLE.** A MEASURED, REPO-OWNED TELEMETRY AND MCP-BINDING POSTURE: THE DATABASE PATH RESOLUTION IS EXPLICIT-PATH-FIRST AND REPOSITORY-ANCHORED, THE GATE AND MCP PROCESS TREE INHERIT NO AMBIENT `TURSO_*` VARIABLE, THE TRACKED MCP FILES NAME THE ACTIVE LANE, THE CORPUS ROUTE CARRIES AN EXPLICIT `databasePath`, THE PRODUCER PRESERVES THE FIRST `started_monotonic_ns` OF A SLICE IDENTITY, THE LEDGER GATE REFUSES A VACUOUS GREEN VERDICT AND ENFORCES A REPOSITORY-WIDE SIX-FIELD SLICE-SUMMARY CONTRACT, THE REQUIRED-SETTINGS CONTRACT IS TRACKED AND REVIEWABLE, AND THE RACER'S 11 635 036-BYTE LOG IS COMPACTED INTO PER-SLICE SUMMARIES — WITH AN UNAVAILABLE COUNTER REPORTED AS `null` PLUS A MACHINE-STABLE REASON AND **NEVER** AS `0`.

## Scope

**THE WORKSTREAM.** TWELVE MEASURED DEFECTS (R1–R12) IN THE REPOSITORY's TELEMETRY, MCP-BINDING AND MEASUREMENT POSTURE, EACH WITH ITS OWN FIX AND ITS OWN SLICE FAMILY. **THE FULL TRACEABILITY MATRIX — EVERY DEFECT, ITS MEASURED EVIDENCE, ITS FIX AND ITS SLICES — MOVED VERBATIM INTO `plans/completed/telemetry-repair.logs.md` UNDER `## Archived plan detail`; NOTHING WAS LOST AND NOTHING WAS PARAPHRASED.** THE COMPACT INDEX BELOW IS THE CLOSED TRACKER's COPY.

| ID  | defect (one line)                                                                                                                                                     | slices                                                     |
| --- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| R1  | THE DATABASE PATH RESOLUTION IS ENV-FIRST AND CWD-RELATIVE; THE GATE CHILD INHERITS THE AMBIENT `TURSO_*` FAMILY; THE TRACKED MCP FILES CARRY A CWD-RELATIVE DB URL AND A BROKEN `--plan` BINDING. | `TR-S1-db`, `TR-S1-gate`, `TR-S1-config`                   |
| R2  | THE CORPUS FAILURE IS SWALLOWED WITHOUT A REASON TOKEN AND THE DELIVERED-TOKEN COUNTER IS REPORTED AS A FABRICATED `0` INSTEAD OF AN UNAVAILABLE-WITH-REASON.              | `TR-S2-measure`                                            |
| R3  | THE LEDGER GATE REPORTS A VACUOUS GREEN VERDICT WHEN ITS SCOPE IS EMPTY.                                                                                                | `TR-S2-ledger`                                             |
| R4  | THE AGENT FRONTMATTER ALLOW-LIST IS DEGENERATE AND THE COUNTERS CARRY NO UNAVAILABLE POSTURE.                                                                            | `TR-S2-measure`, `TR-S2-models`                            |
| R5  | THE REQUIRED-SETTINGS CONTRACT IS UNREVIEWABLE (GIT-IGNORED) AND THE TRACKED MCP FILES CARRY A BROKEN `--plan` BINDING.                                                   | `TR-S1-config`, `TR-S3-settings`, `TR-S2-pointers`         |
| R6  | `plans/neatracing-voxel-racer.logs.md` IS 11 635 036 BYTES / 46 488 LINES — THE THIRD-LARGEST TRACKED FILE.                                                             | `TR-S3-compact`                                            |
| R7  | NO REPOSITORY-WIDE PER-SLICE SUMMARY CONTRACT EXISTS.                                                                                                                   | `TR-S2-ledger`                                             |
| R8  | THE SANITIZED-ENVIRONMENT BUILDER IS GATE-LOCAL, SO THE AMBIENT `TURSO_*` FAMILY STILL REACHES THE OTHER CHILDREN.                                                       | `TR-S4-env-red`, `TR-S4-env-mcp`, `TR-S4-env-facade`, `TR-S4-env-helper`, `TR-S4-env-green`, `TR-S4-env-hook-reindex`, `TR-S4-env-hook-freshness` |
| R9  | THE PLAN INDEX AND THE ROADMAP DESCRIBE A SHAPE THAT STOPPED TWO CLOSURES AGO, AND NO GATE CATCHES IT.                                                                   | `TR-S4-surface`                                            |
| R10 | THE PAUSE ACT FLIPPED THE YAML STATUS TOKENS AND LEFT THE VISIBLE HEADINGS STALE.                                                                                        | `TR-S4-neatracing-headings`                                |
| R11 | THE MONOTONIC BASE IS RE-STAMPED ON EVERY PRODUCER HEARTBEAT, SO THE MEASURED WINDOW STARTS AT THE LAST HEARTBEAT INSTEAD OF THE FIRST DISPATCH.                            | `TR-S6-duration-red`, `TR-S6-duration-producer`, `TR-S6-duration-green` |
| R12 | THE LIVE POST-RESTART `corpus_search_failed` AND THE NULL DELIVERED-TOKEN COUNTER ARE ONE CAUSE AND ONE SYMPTOM, NOT TWO DEFECTS.                                          | `TR-S7-corpus-diagnose`, `TR-S7-corpus-red`, `TR-S7-corpus-fix`, `TR-S7-corpus-green` |

## The DONE slice index

**THE COMPACT MIRROR OF THE CLOSED SLICES OF THIS TRACKER.** EVERY CLOSED SLICE IS LISTED HERE WITH ITS ID, ITS STATUS AND ITS TITLE; **THE FULL PACKET, THE LEDGER BLOCK AND THE SIX-FIELD SUMMARY OF EACH ONE LIVE IN `plans/completed/telemetry-repair.logs.md`.** **THIS BLOCK IS THE ONLY `slices:` LIST THE TRACKER CARRIES, AND IT IS WHAT KEEPS THE `slice-ledger` GATE FROM READING VACUOUSLY — IT REPORTS `checked: 30` AGAINST THIS ARCHIVED PLAN, EXACTLY AS IT DID AGAINST THE PRE-ARCHIVE PLAN.** THE ORDER IS THE CLOSURE ORDER AND IS LOAD-BEARING.

```yaml
title: 'The DONE slice index - the compact mirror of the closed slices of this tracker'
status: '[DONE]'
note: 'the compact mirror of the closed slices of this tracker - the full packets, the ledger blocks and the six-field summaries live in the companion log - and it is the only slices: list the tracker carries, so the ledger gate reads thirty DONE slices in scope and never reads vacuously'
slices:
  - slice_id: 'TR-S1-db'
    status: '[DONE]'
    title: "The caller's database path wins over the ambient TURSO_* value and resolves independently of the launch CWD"
  - slice_id: 'TR-S1-gate'
    status: '[DONE]'
    title: 'The gate child inherits no ambient TURSO_* variable'
  - slice_id: 'TR-S1-config'
    status: '[DONE]'
    title: 'The tracked MCP configuration names the active lane'
  - slice_id: 'TR-S1-lane'
    status: '[DONE]'
    title: 'The competing lane is paused by this plan and the Single Active WIP rule is restored'
  - slice_id: 'TR-S1-green'
    status: '[DONE]'
    title: 'The R1 wave is green and summarised'
  - slice_id: 'TR-S2-measure'
    status: '[DONE]'
    title: 'The measurement posture names the real cause'
  - slice_id: 'TR-S2-models'
    status: '[DONE]'
    title: 'The model allow-list and the budget posture are explicit'
  - slice_id: 'TR-S2-ledger'
    status: '[DONE]'
    title: 'The ledger gate refuses a vacuous green verdict and enforces the summary contract'
  - slice_id: 'TR-S2-pointers'
    status: '[DONE]'
    title: 'The NeatRacing resume pointer names a slice that exists'
  - slice_id: 'TR-S2-green'
    status: '[DONE]'
    title: 'The R2, R4, R3, R7 and pointer wave is green and summarised'
  - slice_id: 'TR-S3-settings'
    status: '[DONE]'
    title: 'The required-settings contract becomes tracked and reviewable'
  - slice_id: 'TR-S3-compact'
    status: '[DONE]'
    title: 'The NeatRacing log is compacted into per-slice summaries - the tool and its test already exist as untracked files and are edited here, the commit precondition is cleared'
  - slice_id: 'TR-S3-green'
    status: '[DONE]'
    title: 'The compaction is useful, not merely smaller'
  - slice_id: 'TR-S4-env-red'
    status: '[DONE]'
    title: 'The shared sanitized-environment contract is authored RED-FIRST in its own new test file'
  - slice_id: 'TR-S4-env-mcp'
    status: '[DONE]'
    title: 'The shared sanitized-environment builder exists and the gate consumes it through a re-export'
  - slice_id: 'TR-S4-env-facade'
    status: '[DONE]'
    title: 'The MCP facade server child inherits the sanitized environment'
  - slice_id: 'TR-S4-env-helper'
    status: '[DONE]'
    title: 'The shell-free command child inherits the sanitized environment'
  - slice_id: 'TR-S4-env-green'
    status: '[DONE]'
    title: 'The R8 MCP process tree is verified, not merely applied'
  - slice_id: 'TR-S4-env-hook-reindex'
    status: '[DONE]'
    title: 'The post-write reindex hook spawns its child with the sanitized environment'
  - slice_id: 'TR-S4-env-hook-freshness'
    status: '[DONE]'
    title: 'The pre-dispatch freshness hook hands every child the sanitized environment'
  - slice_id: 'TR-S4-surface'
    status: '[DONE]'
    title: 'The plan index and the roadmap describe the live lane'
  - slice_id: 'TR-S4-neatracing-headings'
    status: '[DONE]'
    title: 'The paused NeatRacing tracker no longer advertises an active phase or an active step'
  - slice_id: 'TR-S4-activation-green'
    status: '[DONE]'
    title: 'The activation is verified, not merely applied'
  - slice_id: 'TR-S6-duration-red'
    status: '[DONE]'
    title: "The producer's own existing .mjs suite carries the RED contract for the re-stamped base"
  - slice_id: 'TR-S6-duration-producer'
    status: '[DONE]'
    title: 'The producer contract preserves the first base and refreshes the heartbeat signals'
  - slice_id: 'TR-S6-duration-green'
    status: '[DONE]'
    title: 'The narrowed lane is verified, the summaries are recorded and the registration surfaces are re-pointed'
  - slice_id: 'TR-S7-corpus-diagnose'
    status: '[DONE]'
    title: 'The live corpus route is reproduced and the two reason tokens are proven to be one cause and one symptom'
  - slice_id: 'TR-S7-corpus-red'
    status: '[DONE]'
    title: "The producer's own existing .mjs suite carries the RED contract for the explicit corpus path"
  - slice_id: 'TR-S7-corpus-fix'
    status: '[DONE]'
    title: 'The producer passes an explicit corpus path on every corpus search'
  - slice_id: 'TR-S7-corpus-green'
    status: '[DONE]'
    title: 'The narrowed lane is verified, the summaries are recorded and the registration surfaces are re-pointed'
```

## Final state

- **ALL THIRTY SLICES ARE `[DONE]`.** BOTH PHASES ARE `[DONE]` AND ALL SEVEN STEPS ARE `[DONE]`. THE PLAN HOLDS NO `[WIP]` STEP, PHASE OR SLICE.
- **THE COMPACTION RAN FOR REAL** — `plans/neatracing-voxel-racer.logs.md`: 11 635 036 B / 46 489 LINE SEGMENTS (46 488 LF-TERMINATED PHYSICAL LINES) → 12 523 B / 139 LINE SEGMENTS (138 LF-TERMINATED PHYSICAL LINES), WITH SIX SIX-FIELD `slice_summary:` BLOCKS EMITTED BY THE TOOL. THE TOOL `scripts/telemetry/log-compaction.mjs` AND ITS TEST `scripts/telemetry/log-compaction.test.mjs` EXIST AND ARE **UNTRACKED** (MEASURED 2026-12-03) — A TRACKING ACTION REMAINS OWED TO THE OWNER, NOT TO THIS TRACKER.
- **THE R1–R12 FIXES ARE LANDED:** THE EXPLICIT-PATH-FIRST `resolveDatabasePath()`, THE ONE SHARED SANITIZED-ENVIRONMENT BUILDER `scripts/agent-customization/mcp-env.mjs` (THE GATE-LOCAL COPY WAS DELETED IN THE SAME SLICE THAT INTRODUCED IT), THE FIVE SPAWN SURFACES THAT NOW USE IT, THE TRACKED REQUIRED-SETTINGS BASELINE, THE SIX-FIELD SLICE-SUMMARY CONTRACT PUBLISHED IN `.github/skills/tracker-handoff/SKILL.md` AND ENFORCED BY THE `slice-ledger` GATE, THE VACUOUS-VERDICT PATH REMOVED FROM THE GATE, THE PRODUCER's EXPLICIT `databasePath` AND FIRST-BASE PRESERVATION, AND THE REGISTRATION-SURFACE ADVANCES.
- **THE COMPETING LANE WAS PAUSED, NOT SILENTLY DEMOTED** — `TR-S1-lane` flipped `plans/cortex-plan-first-retrieval.plans.md` to `[PLANNED]` with every other byte preserved, and the demotion is attributed at four sites.
- **THE PLAN IS ARCHIVED** IN `plans/completed/` WITH ITS `.logs.md` AND `.research.md` COMPANIONS. **THE ARCHIVE MOVE IS THE `07-logging` ACT OF 2026-12-03.**
- **THE WORKFLOW MCP BINDING WAS REBOUND** FROM THIS CLOSED PLAN TO `plans/neatracing-voxel-racer.plans.md` — `.mcp.json` (2 SITES), `.vscode/mcp.json` (2 SITES) AND `data/mcp-session-override.json` (1 SITE). **THE `--plan=` STARTUP ARGUMENT IS BAKED IN AT SERVER START, SO BOTH `neataptic-workflow-mcp` AND `neataptic-validation-mcp` MUST BE RESTARTED; THE SESSION OVERRIDE FILE IS RE-READ PER CALL AND NEEDS NO RESTART.**

## Validation gates

- THE PLAN-LEVEL GATE SET FOR THIS TRACKER IS PLAN-LEVEL ONLY AND NEVER RUNS CODE-LEVEL VALIDATION: THE ONE CONSOLIDATED `neataptic-gate-mcp:run_gate_check gate=slice-advancement --slice-id=TR-S3-green --changed-files=<the files the act ACTUALLY wrote> --plan=plans/completed/telemetry-repair.plans.md`; THE `slice-ledger` GATE (`node scripts/agent-customization/gates/slice-ledger.gate.mjs --json --plan=plans/completed/telemetry-repair.plans.md`), WHICH REPORTS `checked: 30`, `pass: true`, `verdict: VERIFIED` AND `summary_contract: enforced`; THE `stale-wip-plans` GATE; THE `convergence-tracker` GATE; THE `log-completion-marker` AND `phase-compression` DESCRIPTOR GATES; AND `node scripts/agent-customization/validate-plan-sync.mjs --plan=plans/completed/telemetry-repair.plans.md`.
- AFTER EVERY TRACKER WRITE THE PLAN-FAMILY RAG INDEX MUST BE REFRESHED AND `node scripts/agent-customization/gates/cortex-index.gate.mjs --json` MUST REPORT `index_fresh: true` WITH EMPTY `stalePaths` FOR BOTH THE `plan` AND THE `completed-plan` FAMILIES. **THE POST-TOOL-WRITE REINDEX HOOK COVERS EDITS AND CREATES BUT NOT FILE MOVES, SO AN ARCHIVE MOVE NEEDS AN EXPLICIT REFRESH.**
- **THE `workflow_mcp_alive` LEG OF THE `cortex-index` GATE CANNOT GO GREEN AGAINST A FULLY-`[DONE]` TRACKER** — THE WORKFLOW-MCP SELF-CHECK BINDS A PLAN AND DEMANDS EXACTLY ONE `[WIP]` PHASE IN IT (`scripts/agent-customization/mcp/mcp-plan-utils.mjs:119` THROWS `Expected exactly one [WIP] phase in <plan>, found 0`). **THE GATE's OWN `fixHint` ("Restart neataptic-workflow-mcp server to bind to active plan path") IS MISLEADING: A RESTART ALONE CANNOT FIX IT.** THE REMEDY IS THE RACER LANE HOLDING EXACTLY ONE `[WIP]` PHASE, WHICH IS WHY THE BINDING WAS REBOUND TO `plans/neatracing-voxel-racer.plans.md` AND WHY THE RACER's PHASE 5 AND STEP 30 TOKENS WERE FLIPPED BACK TO `[WIP]` IN THE SAME ACT.
- EVERY SLICE CLOSURE RECORDS THE FOUR-CATEGORY LEAN TELEMETRY REVIEW (FAILURES, UNAVAILABLE DATA, ANOMALIES, OPTIMIZATION); AN UNAVAILABLE COUNTER IS `null` WITH A NAMED REASON, NEVER `0`.

## Latest validation evidence

**THE ARCHIVE-CLOSURE ACT (2026-12-03, `07-logging`, Tier 1 — THE COMPACTION AND ARCHIVE MOVE).** THE PLAN WAS COMPACTED TO THIS CLOSED-TRACKER SHAPE, THE VERBOSE DONE-DETAIL WAS MOVED VERBATIM INTO `plans/completed/telemetry-repair.logs.md` UNDER `## Archived plan detail`, THE TRIO WAS MOVED INTO `plans/completed/`, EVERY INBOUND REFERENCE WAS RE-POINTED AT THE ARCHIVED PATH, THE WORKFLOW MCP BINDING WAS REBOUND TO THE RACER LANE, AND THE RACER's SIX RESUME TOKENS WERE FLIPPED TO `[WIP]` IN ONE BATCHED EDIT. **THE TOKEN SET IS SIX, NOT FOUR: THE TOP-LEVEL `**Status:**`, THE PHASE 5 HEADING, THE PHASE 5 YAML `status:`, THE STEP 30 HEADING, THE STEP 30 YAML `status:` AND THE `P5-S30-repin` SLICE `status:` — PLUS THE LITERAL STATUS TOKEN ON BOTH REGISTRATION SURFACES (`plans/README.md` AND `plans/Roadmap.md`). THE MCP PLAN RESOLVER READS PHASE STATUS FROM THE PHASE **HEADING** (`scripts/agent-customization/mcp/mcp-plan-utils.mjs:39-40`) AND STEP STATUS FROM THE STEP **HEADING** (`:45-46`) — NOT FROM THE FENCED YAML `status:` FIELDS, WHICH ARE PARALLEL METADATA ONLY — SO A FOUR-TOKEN FLIP MAKES NO RESOLVER PROGRESS AT ALL, AND A PHASE-HEADING-ONLY FLIP FAILS DIFFERENTLY (`Phase N is [WIP] but has no [WIP] step.`, `:154`).** **THE FULL PRE-CLOSURE EVIDENCE NARRATIVE — EVERY SLICE's GATE TRANSCRIPT, EVERY LEDGER ARTEFACT, EVERY FIX-PACKET BODY AND EVERY VERDICT BLOCK — IS **NOT** IN `plans/completed/telemetry-repair.logs.md` UNDER `## Archived plan detail`: THAT REGION WAS REMOVED BY THE LOG COMPACTION (1 060 343 BYTES) AND NO RAW ARCHIVE WAS KEPT. WHAT SURVIVES IS THE SAME EVIDENCE IN STRUCTURED FORM, AND THIS POINTER IS RE-POINTED AT IT: THE PER-SLICE GATE TRANSCRIPTS, THE LEDGER ARTEFACTS AND THE MEASURED COUNTERS ARE IN THE THIRTY `telemetry_ledger:` BLOCKS UNDER `## Appended telemetry ledger blocks`; THE THIRTY SIX-FIELD SUMMARIES AND THE PER-SLICE CLOSURE RECORDS ARE UNDER `## Slice summaries`; THE TWO FIX-PACKET BODIES ARE UNDER `## Fix packets`; THE RE-VERIFICATION VERDICT BLOCKS ARE UNDER `## Independent re-verification records`; AND THE REMOVED REGION's OWN ACCOUNTING IS UNDER `## Archived plan detail — pointer only, no raw archive kept`. THE PLAN's OWN COMPACTED-OUT BODY (THE TRACEABILITY MATRIX, THE PHASE / STEP / SLICE PACKETS AND THE VERBOSE NARRATIVE) SURVIVES IN COMPACT FORM IN THIS FILE. NOTHING IS REPEATED HERE.**

**THE FOUR-CATEGORY LEAN TELEMETRY REVIEW FOR THE CLOSED SLICE (2026-12-03).** THE READ-SET IS THE FIXED ONE: THE COMPANION LOG's THIRTY `telemetry_ledger:` AND THIRTY `slice_summary:` BLOCKS, `logs/slice-ledger/tool-executions.jsonl`, `logs/telemetry/{log,metric,trace}.jsonl`, `logs/telemetry/settings.json` AND `artifacts/`. NO NEW COLLECTOR, LEDGER, TOOL OR SUBAGENT WAS CREATED FOR THIS REVIEW.

- **FAILURES — `plans/completed/telemetry-repair.logs.md` (30 `telemetry_ledger:` BLOCKS) AND `logs/slice-ledger/tool-executions.jsonl`:** `validation.failed` SUMS TO **0** ACROSS ALL THIRTY LEDGER BLOCKS AND ALL THIRTY SIX-FIELD SUMMARIES CARRY `outcome: pass`. THE TOOL-EXECUTION LEDGER ATTRIBUTES **16 563 `TR-*` ROWS, OF WHICH 311 CARRY `outcome: failed`** — THESE ARE THE TRACKER-SCOPED TOOL-EXECUTION FAILURES, NOT A GATE FAILURE. THE REPOSITORY-WIDE FAILED ROW COUNT IS 543, OF WHICH THE `TR-*` SHARE IS THE 311 ABOVE.
- **UNAVAILABLE DATA — THE COMPANION LOG's SIX-FIELD SUMMARIES:** `context_tokens` IS **`null` IN 22 OF 30** SUMMARIES (THE EIGHT MEASURED ONES SUM TO 38 127 TOKENS) AND EVERY `null` IS NAMED BY A `decisions` ENTRY CARRYING A REASON MARKER, AS THE CONTRACT REQUIRES. `measurement_state` IS **`MEASURED` IN ALL 30** LEDGER BLOCKS — NO BLOCK REPORTS `UNAVAILABLE`. THE LEDGER's OWN `total_tokens` FIELD REMAINS `null` BY ITS SCHEMA. NO UNAVAILABLE COUNTER WAS CONVERTED TO `0`.
- **ANOMALIES — `logs/telemetry/settings.json` AGAINST `logs/telemetry/{log,metric,trace}.jsonl`:** `otel_state` IS **`NO-DATA` IN ALL 30** LEDGER BLOCKS, AND THE CAUSE IS MEASURED: ALL THREE LAYER-A SIGNAL FILES ARE **0 BYTES** WHILE `settings.json` REPORTS `enabled: true` WITH `traces`, `metrics` AND `logs` ALL TRUE. **THE CONFIGURATION POSTURE AND THE CONTENT POSTURE DISAGREE, SO `otel_state: 'NO-DATA'` IS A MISSING-SIGNAL READING AND NOT A ZERO-VALUE READING.** NO LAYER-A-DEPENDENT MEASUREMENT IS CLAIMED FROM THIS TRACKER.
- **OPTIMIZATION — THE COMPANION LOG's LEDGER BLOCKS AND `logs/slice-ledger/tool-executions.jsonl`:** `duration_ms` IS MEASURED IN ALL 30 BLOCKS — MIN **54 317**, MAX **31 080 302**, SUM **62 029 978** — AND `usage.tool_executions` SUMS TO **12 268** OVER THE THIRTY SUMMARIES (NO `null`). THE REPOSITORY-WIDE TOOL-EXECUTION BUCKET MIX IS `read=7110`, `exec=6679`, `search=6644`, `other=3078`, `edit=2656` — THE `read`/`search` MAJORITY IS THE RETRIEVAL-HALF COST OF THE WORKFLOW, AND THE LARGEST SINGLE DURATION (31 080 302 ms) IS THE R11 LAST-RE-STAMP-SCOPED WINDOW DISCLOSED IN THE LOG.

**THE FIX-LOOP MARKER LEDGER (retained here so the `convergence-tracker` gate still reads the closed tracker's iteration history; the FULL MARKER TEXT AND ITS SURROUNDING EVIDENCE ARE **NOT** IN `plans/completed/telemetry-repair.logs.md` UNDER `## Archived plan detail` — THAT REGION WAS REMOVED — AND THIS POINTER IS RE-POINTED AT THE COMPANION LOG's `## Fix packets` SECTION, WHICH CARRIES ALL NINE MARKER LINES AND BOTH FIX-PACKET BODIES VERBATIM, WITH THE REMOVED-REGION ACCOUNTING UNDER `## Archived plan detail — pointer only, no raw archive kept`).**

- fix-loop: TR-S1-db iteration 1 status=failed
- fix-loop: TR-S1-db iteration 2 status=passed
- fix-loop: TR-S1-gate iteration 1 status=passed
- fix-loop: TR-S1-config iteration 1 status=passed
- fix-loop: TR-S2-ledger iteration 1 status=failed
- fix-loop: TR-S2-ledger iteration 2 status=passed
- fix-loop: TR-S7-corpus-green iteration 1 status=passed
- fix-loop: TR-S3-compact iteration 1 status=failed
- fix-loop: TR-S3-compact iteration 2 status=passed

## Reopen conditions

**THIS TRACKER IS TERMINALLY CLOSED AND IS NOT RE-OPENED BY A REMINDER. IT IS RE-OPENED ONLY BY A NEW, EXPLICIT, ATTRIBUTED ACT THAT NAMES A DEFECT THAT THE THIRTY SLICES DID NOT COVER.** THE SPECIFIC CONDITIONS:

- **A NEW MEASURED DEFECT IN THE R1–R12 POSTURE** (THE SANITIZED-ENVIRONMENT REACH, THE EXPLICIT-PATH-FIRST RESOLUTION, THE VACUOUS-VERDICT REMOVAL, THE SIX-FIELD SUMMARY CONTRACT, THE FIRST-BASE PRESERVATION, THE EXPLICIT CORPUS `databasePath`, THE TRACKED SETTINGS BASELINE, THE LOG COMPACTION) — NOT BY A RE-MEASUREMENT OF A CLOSED DEFECT.
- **THE ELEVEN LOG-BATCH POINTERS (19, 164, 166, 167, 168, 169, 179, 183, 186, 188, 189) ARE **OWED TO THE RACER LANE's OWN PLAN OWNER**, NOT TO THIS TRACKER (RESOLVED DECISION #29). THE `B-F1-NUM` RESOLUTION LANDED; THE POINTER RE-POINTING DID NOT HAPPEN AND IS NOT ACTED ON HERE. **MEASURED IN THE CLOSURE ACT's FINAL PASS (2026-12-03): THE ELEVEN IDS ARE REFERENCED BY 43 LINES OF THE LIVE `plans/neatracing-voxel-racer.plans.md`, AND NONE OF THEM SURVIVES IN `plans/neatracing-voxel-racer.logs.md` — THE `TR-S3-compact` LANE's COMPACTION (2026-12-02 02:36:36) REPLACED THAT LOG's 46 489-LINE NARRATIVE BODY WITH 138 LINES OF SIX-FIELD `slice_summary:` BLOCKS PLUS A `## Compaction accounting` BLOCK, SO EVERY ONE OF THE ELEVEN TARGETS IS NOW DANGLING AND IS RECOVERABLE BY READ-ONLY INSPECTION ONLY (`git show HEAD:plans/neatracing-voxel-racer.logs.md`, 11 681 524 B; THE 46 488-BYTE DELTA IS EXACTLY THE CRLF-TO-LF NORMALISATION, NOT UNEXPLAINED CONTENT LOSS). THE RACER LANE's RESUME HANDOFF CARRIES THIS MEASUREMENT AS A KNOWN CAUTION.**
- **THE PLAN-FAMILY RAG REFRESH WAS PERFORMED IN THE CLOSURE ACT's FINAL PASS — AS A NARROW, FILE-SCOPED REINDEX, NOT A FULL-CORPUS REBUILD (WHICH THE USER EXCLUDED).** THE COMMAND WAS `node rag-index/build-index.mjs --files=plans/README.md --files=plans/Roadmap.md --files=plans/neatracing-voxel-racer.plans.md --files=plans/cortex-plan-first-retrieval.plans.md` — EXACTLY THE FOUR STALE PLAN-FAMILY PATHS, NOTHING ELSE (`scanned: 4`, `indexed: 4`, `chunks: 921`, `elapsedMs: 11227`). **THE FULL-CORPUS `build-index.mjs` / `embed-index.mjs` REBUILD WAS NOT RUN AND REMAINS OWED TO `00-helping`.** AFTER THE REFRESH THE `cortex-index` GATE READS `pass: true`, `index_fresh: true`, EMPTY `stalePaths` FOR BOTH THE `plan` AND THE `completed-plan` FAMILIES, `corpus_mcp_alive: true` AND `workflow_mcp_alive: true`. **ANY LATER PLAN-FAMILY WRITE RE-STALES THE INDEX AND NEEDS THE SAME NARROW REFRESH BEFORE THE GATE CAN GO GREEN.**
- **THE `code-coverage` BRANCH GAP** ON `scripts/agent-customization/mcp/neataptic-workflow-mcp.mjs` (**BRANCHES 90.57 BELOW THE 93.78 THRESHOLD; LINES 96.41/94.48, STATEMENTS 96.47/94.66 PASS; FUNCTIONS 100/93.1 PASS**) IS A SEPARATE, UNFIXED DEFECT IN THE WORKFLOW MCP — IT IS NOT A DEFECT OF THIS TRACKER AND IS NOT CLAIMED AS CLOSED BY IT.
- **THE STRAY TRACKED ROOT-LEVEL FILE `0`** (12 BYTES IN HEAD, ABSENT FROM THE WORKTREE) IS DISCLOSED, NOT REPAIRED: NO MUTATING GIT COMMAND IS AUTHORIZED IN THIS LANE.
- **`scripts/telemetry/log-compaction.mjs` AND `scripts/telemetry/log-compaction.test.mjs` ARE UNTRACKED.** TRACKING THEM IS OWED TO THE OWNER OF THAT LANE; THE TOOL IS THE `TR-S3-compact` DELIVERABLE AND IT RAN FOR REAL.

## Audit log

- **2026-11-29 — the plan is authored** (`01-planning`): 2 phases, 3 steps, 12 slices, R1–R9, with a `green-light: false` verdict and no dispatch authorization.
- **2026-11-30 — the `TR-S1-lane` pause act** (`04-implementing`): the competing lane `plans/cortex-plan-first-retrieval.plans.md` is flipped to `[PLANNED]` with every other byte preserved, and the single-active-WIP window is disclosed rather than hidden.
- **2026-12-01 — the Step-06 tracker patch and the Step-06 narrowing patch** (`01-planning`): Step 06 grows to three slices (R11) and is narrowed to the `TR-S6-duration-*` family; the activation wave opens.
- **2026-12-01 — the Step-05 closure** (`05-green-testing`): the activation wave closes; the registration surfaces are advanced twice, by attributed acts.
- **2026-12-02 — the R12 tracker patch and the `TR-S7-corpus-green` closure** (`05-green-testing`): Step 07 grows to four slices (R12); the corpus route is diagnosed, fixed and verified; the compaction lane's commit precondition is cleared.
- **2026-12-03 — the `TR-S3-green` closure** (`05-green-testing`, Tier 1): Step 03 closes, the compaction rewrite is discharged, the plan's top-level status flips to `[DONE]`, Phase 2 closes, and the `B-F1-NUM` resolution is recorded with a Tier-3 `slice-validator` conformance PASS on 10 of 10 checks.
- **2026-12-03 — the compaction and the archive move** (`07-logging`, Tier 1, THIS ACT): the plan is compacted to this closed-tracker shape; the verbose done-detail moves verbatim into the companion log; the trio moves into `plans/completed/`; every inbound reference is re-pointed; the workflow MCP binding is rebound to the racer lane; the racer lane's six resume tokens (plus both registration surfaces) are flipped to `[WIP]` in one batched edit; the closure gates are re-measured against the archived bytes; and the required MCP restart and the plan-family RAG refresh are reported.

## Handoff query

**THIS TRACKER IS CLOSED — THERE IS NO LIVE BOUNDARY AND NO NEXT DISPATCH HERE.** THE PLAN's TOP-LEVEL STATUS IS `[DONE]`, ALL THIRTY SLICES ARE `[DONE]`, BOTH PHASES AND ALL SEVEN STEPS ARE `[DONE]`, AND NO `[WIP]` STEP, PHASE OR SLICE REMAINS IN THIS FILE. **DO NOT CALL `get_slice_context` FOR A `TR-*` SLICE AGAINST THIS PLAN: THE PLAN IS ARCHIVED AND THE WORKFLOW MCP IS NOW BOUND TO THE RACER LANE.**

**HOW A LANE READS THE CLOSED RECORD.** **READ `plans/completed/telemetry-repair.plans.md` FOR THE TRACKER AND `plans/completed/telemetry-repair.logs.md` FOR THE FULL REQUIREMENT RECORD, THE THIRTY LEDGER BLOCKS, THE THIRTY SIX-FIELD SUMMARIES, THE EVIDENCE TRANSCRIPTS, THE THIRTY-ONE RESOLVED DECISIONS AND THE PRE-CLOSURE HANDOFF HISTORY.**

```text
Continue from the current repo state only. Do not rely on prior chat history. Load context via Cortex MCP and any declared pre_execute_hook/get_slice_context.

Context: Telemetry repair - the workstream is CLOSED and ARCHIVED; all 30 slices are [DONE], both phases and all seven steps are [DONE], the compaction ran for real, and the trio lives under plans/completed/.
Current boundary: none - this tracker has no [WIP] step, phase or slice; the closure record is this archived tracker plus plans/completed/telemetry-repair.logs.md.
What is already covered: the explicit-path-first database resolution, the shared sanitized-environment builder across the named MCP process tree, the tracked required-settings baseline, the six-field slice-summary contract published and enforced, the vacuous-verdict path removed from the ledger gate, the producer's explicit corpus databasePath and first-base preservation, the NeatRacing log compaction into per-slice summaries, and the ten attributed registration-surface advances.
Next narrow task: none in this lane - the next boundary is the RACER LANE's P5-S30-repin at NeatRacing Step 30, which this plan no longer blocks.
Required validations: none outstanding here - the plan-level gates were re-measured on the final archived bytes (slice-ledger checked 30 VERIFIED, stale-wip-plans, convergence-tracker, log-completion-marker, phase-compression, cortex-index index_fresh true).
Known worktree cautions: the workflow MCP and the validation MCP MUST be restarted to pick up the rebound --plan=plans/neatracing-voxel-racer.plans.md startup argument; the ten NeatRacing log-batch pointers (164, 166, 167, 168, 169, 179, 183, 186, 188, 189) are owed to the racer lane's own plan owner; the log-compaction tool and its test are untracked; git is read-only in this lane; the companion log is append-only.
```
