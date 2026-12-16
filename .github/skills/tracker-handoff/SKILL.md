---
name: tracker-handoff
description: 'Use when: standardizing plan/log trackers and handoff blocks.'
argument-hint: 'Describe the tracker path, active vs closed intent, single-lane or parallel-lane state, history to compress, validations required, and what the next session must resume safely.'
user-invocable: true
disable-model-invocation: false
skills:
  - plan-sync-validation
  - plan-alignment
  - summarizing-session-log
  - green-validation-gates
---

> **Search policy:** Follow the Cortex-First Search Policy from the `research-methodology` skill. Prefer Cortex MCP tools (`search_corpus`, `search_context`, `search_advanced`, `load_chunk`, `traverse_graph`) over native tools (`grep`, `glob`, `view`). Use native tools only as fallback when Cortex is degraded.

# Tracker And Handoff Playbook

Use this skill when work needs durable continuity in markdown tracker files.

This skill is the canonical workflow for `.plans.md` and `.logs.md` structure in
NeatapticTS. It owns tracker status markers, compression rules for old work, the
required `Handoff query` section that makes WIP sessions safe to resume with a
copy-paste prompt, explicit closure mechanics for finished plans, and the
parallel-lane rules needed when one workstream honestly has more than one active
frontier.

Other skills may decide **when** a tracker should change, but they should defer
the tracker shape itself to this skill instead of redefining status markers,
handoff layout, compression policy, or archive conventions ad hoc.

## When NOT to use

Do NOT use for non-durable tracking like scratch notes or temporary buffers. Do NOT use for session logs - use `summarizing-session-log` instead.

## When To Use

- A `.plans.md` file needs to be created, rewritten, compressed, or updated.
- A `.logs.md` file needs a concise done-state record.
- A long-running workstream needs a safe continuation prompt for the next
  session.
- Older tracker history has become too verbose and needs compression.
- A workflow skill or agent needs a standard tracker format instead of a custom
  local convention.
- A plan is closing and needs the correct `.plans.md` + `.logs.md` archive pair
  under `plans/completed/`.
- A workstream truly needs parallel active lanes and the tracker must represent
  them intentionally instead of drifting into multiple accidental `[WIP]`
  branches.

## Workflow Diagram

```text
Flowchart summary: "Tracker state" → "Active or closing?"; "Active or closing?" → "Update WIP section" (Active), "Compress to DONE" (Closing); "Update WIP section" → "Refresh handoff query"; "Compress to DONE" → "Create .logs.md"; "Refresh handoff query" → "Run sync gates"; "Create .logs.md" → "Review telemetry (4 categories)"; "Review telemetry (4 categories)" → "Move trio to plans/completed/"; "Move trio to plans/completed/" → "Sync inbound references"; "Sync inbound references" → "Refresh RAG index"; "Refresh RAG index" → "Run sync gates".
```

## Task Packet

Pass a compact packet that names the tracker, the intended tracker state, the
active frontier, and any validations or archive moves that must happen before
the pass can be called complete.

```text
Use tracker-handoff for plans/<Workstream>.plans.md.
Intent: <create | refresh active tracker | compress history | close and archive>.
Current state: <status marker, active frontier, known blocker if any>.
Lane model: <single active lane | named parallel lanes>.
History to compress: <completed sections or none>.
Telemetry review: <slice/phase closure | not a closure pass>.
Archive trio: <plans + logs + research targets under plans/completed/>.
Validation: <manual only | command list>.
Next-session goal: <what the next session should continue safely>.
```

## Quick Start Checklist

1. Identify the file role: active `.plans.md`, accumulating `.logs.md`, or
   closing archive trio.
2. Confirm the tracker vocabulary uses only `[PLANNED]`, `[WIP]`, and `[DONE]`.
3. Preserve detail only at the active frontier; compress completed history into
   short coverage notes.
4. Add, refresh, or intentionally remove `## Handoff query` based on whether the
   workstream is still resumable in-context.
5. If the plan participates in flow-aware steps, run the relevant sync or gate
   command before declaring the pass finished.
6. Run the lean telemetry review (four categories, existing ledgers only) and
   record the four-line result.
7. Summarize what changed, what remains active, and what validation evidence now
   exists.

## Required Workflow

1. Confirm whether the tracker is active, accumulating, closing, or reopening.
2. Decide whether the workstream has one active frontier or a justified
   multi-lane frontier. Default to a single active lane.
3. Normalize the status markers before changing prose; drifted status vocabulary
   causes downstream confusion.
4. Keep the active frontier detailed, but compress completed work into concise
   coverage notes that prevent re-exploration.
5. Add or refresh `## Handoff query` for active work. Remove it from terminally
   closed plans unless the user explicitly wants reopen guidance.
6. If the tracker participates in flow-aware phase steps, update the tracker and
   then run the appropriate sync or gate command from the validation section
   below.
7. If the workstream is closing, create or refresh the same-boundary `.logs.md`
   file before moving the trio into `plans/completed/`.
8. Run the lean telemetry review for the closed slice or phase over the existing
   ledgers and record the four-category result in `## Latest validation
   evidence`.
9. If the trio moved, sync every inbound reference to the archived path and
   refresh the Cortex index; verify freshness before reporting closure.
10. Record only durable evidence in the tracker summary. Do not paste long raw
   command transcripts into the tracker.

## Canonical Tracker Rules

### File Roles

- Use `.plans.md` for active work, pending decisions, next steps, and the live
  `Handoff query`.
- Use `.logs.md` for compressed done-state records and completed work that no
  longer needs active session guidance.
- Keep active trackers in `plans/` and move terminally closed `.plans.md` plus
  `.logs.md` pairs into `plans/completed/`.

### Status Vocabulary And Active Frontier

Every durable tracker should use the same three states:

- `[PLANNED]` for queued work not yet in motion.
- `[WIP]` for the active workstream or active lane.
- `[DONE]` for completed durable coverage.

Apply them consistently:

- The document-level status line should use exactly one of these markers.
- Prefer exactly one active `[WIP]` section in a `.plans.md` file.
- Completed historical sections should become `[DONE]` coverage notes rather
  than verbose transcripts.
- Queued near-term work should be `[PLANNED]`.

### Parallel Workstream Policy

Some workstreams honestly require more than one active lane, but parallelism
must be explicit, named, and bounded.

- Default to one active lane. Multiple `[WIP]` sections are an exception, not a
  convenience.
- Only keep parallel lanes when the work is truly independent enough that one
  lane can pause without blocking the others.
- Name each active lane by responsibility, not by person or session.
- Keep one short coordinator section near the top that states how the lanes
  relate and which lane should move next if only one can progress.
- Give each lane its own next step and validation note so later sessions do not
  have to infer ownership or order.
- Refresh the `Handoff query` so it names the exact lane that the next session
  should continue. Do not make the next session rediscover which lane matters.

### Handoff Query Section

Active `.plans.md` files should include a `Handoff query` section whenever the
workstream may need to continue in a future session.

The section should:

- be easy to copy and paste,
- assume only current repo state, not prior chat history,
- name the current boundary or active work item,
- state what is already covered,
- state the next narrow task,
- include required validations,
- mention known worktree cautions when relevant.

Preferred shape:

````md
## Handoff query

```text
Continue from the current repo state only. Do not rely on prior chat history. Load context via Cortex MCP and any declared pre_execute_hook/get_slice_context.
<workstream-specific continuation prompt>
```
````

Closed `.plans.md` files should normally omit `Handoff query` because the plan
has no in-context follow-up step left to hand off.

### Compression Rules

When a tracker grows too long:

- keep the active frontier detailed,
- compress completed passes into minimal coverage notes,
- keep only the information needed to avoid re-exploring covered work,
- remove repetitive validation transcripts once the result is captured,
- prefer concise extent statements over narrative replay.

### Per-Phase Compression Rule (enforced)

When any phase is marked `[DONE]` — whether the workstream continues or closes —
the owning agent **must** compress that phase's history to a concise coverage
note before authoring the next phase's step packets or closing the workstream.

- Replace verbose step transcripts and raw validation output with a single
  compact summary line, e.g.:
  `[DONE] Phase 2: Implemented X, hardened Y, coverage gate passed.`
- The `phase-compression` gate (enforced in `01.phase-kickoff` and
  `07.tracker-closure`) validates this requirement.
- Do not advance to the next phase or close the workstream until the gate
  evidence is recorded in `VALIDATION_EVIDENCE`.

### Phase Compression Policy

When all steps in a phase are marked `[DONE]` and green validation has passed,
the orchestrator MUST dispatch `07-logging` to compress the completed phase
before advancing to the next phase. Compression means:

1. Move detailed step/slice/VALIDATION_EVIDENCE blocks from the plan file to
   the corresponding `.logs.md` file.
2. Replace the detailed content in the plan file with a compact `[DONE]`
   marker and a reference to the logs file.
3. Keep the phase header, goal, and status as `[DONE]` in the plan file.

This keeps plan files lean and focused on active work. Plan files should never
carry verbose `[DONE]` phase details — those belong in logs.

Skipping phase compression is a workflow violation. The orchestrator must not
advance to the next phase until compression is complete.

### Completion Closure Rule

When a workstream becomes fully complete, the final tracker step is always to
close it deliberately.

- Compress the completed `.plans.md` file into a short closed tracker that
  preserves only the durable reopen-point context.
- Add or update a same-boundary `.logs.md` file with the durable done-state
  record.
- Move the closed `.plans.md` file and its same-boundary `.logs.md` record into
  `plans/completed/` as the last tracker action before any next workstream
  begins.
- Remove active-session scaffolding that no longer applies, especially stale
  `Remaining gaps`, `Immediate next steps`, or `Handoff query` sections.
- Do not preserve or emit a next-session handoff prompt on a fully closed plan
  unless the user explicitly asks for reopen guidance.
- If there is still a real next step from the plan's own context, the plan is
  not closed yet and should stay active with a `Handoff query`.

### Archive Trio Rule

A closed workstream moves to `plans/completed/` as a **trio**, never as a lone
file:

| Sibling                    | Moves           | Notes                                                                                   |
| -------------------------- | --------------- | --------------------------------------------------------------------------------------- |
| `plans/<Plan>.plans.md`    | yes             | the tracker                                                                             |
| `plans/<Plan>.logs.md`     | yes             | the durable done-state record                                                           |
| `plans/<Plan>.research.md` | yes when present | research is plan-scoped; `02-researching` owns the `<PlanName>.research.md` sibling rule |

Research artifacts are scoped to the plan they document, so they archive with
it. Never leave an orphaned `.logs.md`, `.research.md`, or `.spec.md` in
`plans/`. A plan whose siblings stayed behind is not archived — it is
half-moved.

### Reference Sync Rule

After the move, every inbound reference to the old `plans/<Plan>.*` path must
point at `plans/completed/<Plan>.*`.

- Sweep `plans/`, `plans/completed/`, `docs/`, `.github/skills/`, `.github/agents/`, `README.md`, and `Roadmap.md`.
- The plan-link extractor drops archived paths silently, so **a clean validator run is not proof of sync**. Verify by re-running the sweep and confirming zero remaining `plans/<Plan>.*` references.
- Record the synced reference list in `VALIDATION_EVIDENCE` so a reviewer can confirm the move without re-deriving it.

### Single Active WIP Rule

At most one plan in `plans/` carries a top-level `**Status:** [WIP]`.

- Other active plans are `[PLANNED]` or `[DONE]`.
- When two or more are `[WIP]`, the tracker pass reports the competing lanes and leaves the surviving-lane choice to the orchestrator. Do not silently demote a lane that still has open work.
- A `[DONE]` plan that still sits in `plans/` root is an archive candidate, not an active lane.

### Immediate RAG Refresh Rule

The `plan` and `completed-plan` index families are derived from `plans/**/*.md`,
so **every tracker write or archive move re-stales the Cortex index**.

- Refresh: `node rag-index/build-index.mjs`.
- Verify: `node scripts/agent-customization/gates/cortex-index.gate.mjs --json` must report `index_fresh: true` with empty `stalePaths` for both families.
- The `PostToolUse` reindex hook covers edit/create but **not** file moves, so the closure pass must refresh explicitly after a move.
- A tracker write or archive without a verified refresh is not a closed workstream — report `TASK_STATUS: PARTIAL` and carry the gap forward.

### Flow-Aware Tracker Closure

Tracker closure runs through the `07.tracker-closure` flow. The flow requires
the `log-completion-marker` gate to pass before the workstream is considered
closed. The gate confirms that a compressed log entry is present and the target
phase is marked `[DONE]`. Closure must also clear the `stale-wip-plans` gate so
an all-`[DONE]` plan cannot remain top-level `[WIP]` after the archive handoff.

When closing a tracker that was run with flow-aware phase steps:

- The `VALIDATION_EVIDENCE` section of the final structured-v1 output block
  must include `log-completion-marker gate: pass` evidence.
- It must also include `stale-wip-plans gate: pass` evidence, confirming the
  archived plan no longer appears as a stale top-level `[WIP]` tracker.
- If the workstream produced gate exceptions, confirm they are recorded in
  `.github/ai-learning/learning-log.jsonl` before compressing.

### Heading And Date Rules

- Use stable undated headings.
- Do not prepend calendar dates to tracker sections.
- Keep section titles reusable across sessions.

## Lean Telemetry Review At Closure

At **every slice closure** and **every phase closure**, run a lean telemetry
review over the **existing ledgers**. It answers four questions and nothing
else: what failed, what was unavailable, what looked anomalous, and what is
worth optimizing.

**No new machinery.** The review reuses the ledgers that already exist. Do not
add a collector, a new ledger file, a new export format, or a new subagent for
this review. If a category has no source, that is a reported gap, not a reason
to build one.

### Fixed read-set

| Ledger                                                        | Records it carries                                                                                                                                                                                                                        | Categories it supports                          |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------- |
| `plans/<Plan>.logs.md` — fenced yaml blocks rooted at `telemetry_ledger:` | `status`, `measurement_state`, `otel_state`, `duration_ms`, `runtime.*`, `usage.token_usage`, `usage.tool_executions`, `validation.*`                                                       | failures, unavailable data, anomalies, optimization |
| `logs/slice-ledger/tool-executions.jsonl`                     | `seq`, `slice_id`, `session_key`, `bucket`, `outcome`                                                                                                                                                                                        | failures (`outcome: failed`), optimization (bucket mix) |
| `logs/telemetry/{log,metric,trace}.jsonl`                     | `name`, `neat.telemetry.signal`, `duration_ms`                                                                                                                                                                                              | anomalies, unavailable data                     |
| `logs/telemetry/settings.json`                                | `enabled`, `signals.*`, `exporter.*`                                                                                                                                                                                                        | unavailable data (signal availability posture)  |
| `logs/telemetry/probe-attribution-sources.json`               | attribution provenance                                                                                                                                                                                                                       | anomalies (attribution gaps)                    |
| `artifacts/*.json`                                            | gate artifacts, for example `shared-validation.json`                                                                                                                                                                                         | failures                                       |

### Category mapping

| Category           | Source fields                                                                                          | Interpretation                                                                     |
| ------------------ | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------- |
| **Failures**       | `validation.failed`, `validation.results[].status`, `outcome: failed` in the slice ledger               | count and name the failing checks; a non-zero `validation.failed` is a closure defect |
| **Unavailable data** | `measurement_state: UNAVAILABLE`, `usage.*.available: false` with a reason                            | an unavailable counter is **null, never zero** — report the reason, not a fabricated 0 |
| **Anomalies**      | `otel_state` in `STALE \| CORRUPT \| NO-DATA`, `measurement_state: CORRUPT`, unexpected `duration_ms` | data quality faults, not task failures                                          |
| **Optimization**   | `duration_ms`, `runtime.heap_used_bytes`, `runtime.rss_bytes`, `usage.token_usage.total_tokens`, `usage.tool_executions` counts, `bucket` distribution | signals for the next slice's tuning; findings only, no code changes here |

### Output shape

Record a four-line block in `## Latest validation evidence` — one line per
category, each naming its evidence source and finding, or `none observed`:

```text
telemetry failures: validation.failed=0 (telemetry_ledger OT-V1-2)
telemetry unavailable data: measurement_state=MEASURED; token_usage.available=false (reason: provider unsupported)
telemetry anomalies: otel_state=NO-DATA (trace.jsonl, 9 records)
telemetry optimization: duration_ms=1840; heap_used_bytes=41200000; bucket mix read=751 exec=706
```

- If a category has **no source at all**, record it as an explicit gap (for example `telemetry anomalies: no source — settings.json has no trace exporter configured`). Never emit silence for a missing category.
- The review **never re-runs** code-level validation. It reads what already happened.
- The review is required at slice closure and phase closure. A closure that omits it is incomplete — report `TASK_STATUS: PARTIAL`.

## The Slice-Summary Contract

Every tracker whose `.logs.md` companion declares a `## Slice summaries` section
carries ONE summary per DONE slice, as a fenced `slice_summary:` block.

The contract is **OPT-IN and the declaration is the trigger**. A tracker whose
companion log declares no `## Slice summaries` section is unaffected. A tracker
that ADOPTS the contract MUST declare that heading explicitly, and a compaction
that CREATES the section MUST emit the heading, so the opt-in trigger actually
fires. The declaration MUST be a **REAL heading OUTSIDE every fenced code
block**: a heading that lies INSIDE a fenced example — of ANY language, `yaml`
included — is part of the example and NEVER adopts the contract.

### The block

```yaml
slice_summary:
  slice_id: TR-S1-db
  outcome: pass
  decisions:
    - The decision the slice took, in one line.
    - The delivered context-token count is UNAVAILABLE with the reason delivered_token_count_unavailable, so it is reported as NULL.
  duration_ms: 426784
  context_tokens: null
  tool_executions: 1490
  evidence:
    - plans/<Plan>.plans.md - '## Latest validation evidence', the closure record
```

- `slice_id` is the **attribution key**. It rides ALONGSIDE the six content
  fields, exactly as a `telemetry_ledger:` block carries `slice_id` and
  `plan_id` alongside its own payload, and it is what makes `duplicate-summary`
  and `unknown-summary-slice` decidable.
- The six **content** fields are exactly `outcome`, `decisions`, `duration_ms`,
  `context_tokens`, `tool_executions` and `evidence`.
- `outcome` is one of `pass`, `fail`, `partial`, `skipped` — never free text.
- `decisions` is the **NON-EMPTY** list of decisions the slice took, and every
  entry is a non-empty string. An EMPTY list is refused: a summary that states
  no decision states no reason.
- `duration_ms`, `context_tokens` and `tool_executions` are **measured
  non-negative whole numbers**, and a measured `0` is **ACCEPTED** — a truthful
  zero is a measurement, not a fabricated one. `null` is the **ONLY**
  expression of an unavailable counter, a negative or fractional value is
  refused, and every `null` counter MUST be named EXPLICITLY by a `decisions`
  entry that states why it is unavailable.
- The counter is named `tool_executions`, because the enforced ledger
  vocabulary is `usage.tool_executions`. NEVER name it `tool_calls`.
- `evidence` names at least one durable pointer: a log batch id, a file path or
  a gate id.

### The plain-scalar rule

The shared parser `scripts/telemetry/ledger-state.mjs` (`parseYamlSubset`)
reads a bare scalar that contains `": "` as a MAPPING, so a decision or an
evidence entry MUST avoid the `": "` sequence (write ` - ` or ` = ` instead) or
it must be quoted.

### The unavailable-counter rule

A `null` counter is HONEST and is accepted — but only when a `decisions` entry
names that counter AND states why it is unavailable. The gate matches the name
on a NORMALIZED form of the entry (lowercased, with every run of
non-alphanumeric characters reduced to an underscore), so `context-token`,
`context token` and `context_tokens` all name the same counter. The entry must
also carry one of these reason markers:

`unavailable`, `not available`, `not measurable`, `not measured`,
`not reported`, `unknown`, `no data`.

A decision that only NAMES the counter, without stating why, is refused: the
reason is the whole point of the null. A MEASURED `0` needs no reason at all.

### The forward-only rule still holds

The summary contract never back-fills: a slice that closed BEFORE the
activation marker is never demanded a summary. A tracker that adopts the
contract carries a summary for every DONE slice that is IN SCOPE of the ledger
contract.

### The refusal reasons

The gate emits exactly five reason tokens for the summary contract, and no
others:

| Reason token              | What it means                                                                    |
| ------------------------- | -------------------------------------------------------------------------------- |
| `missing-summary`         | an in-scope DONE slice carries no `slice_summary:` block                          |
| `duplicate-summary`       | two blocks name the same slice                                                    |
| `malformed-summary`       | a block does not parse, carries no mapping or declares no slice id                |
| `unknown-summary-slice`   | a block names a slice the tracker does not carry                                  |
| `incomplete-summary-field`| one of the six content fields is absent, invalid or misnamed                      |

### The gate never reports a vacuous green

`slice-ledger.gate.mjs` refuses a tracker that carries no DONE slice in scope
with the reason `no-done-slice-in-scope`. A gate that checked NOTHING is never
green, and there is no VACUOUS verdict any more.

### Enforcement

```bash
node scripts/agent-customization/gates/slice-ledger.gate.mjs --json --plan=<active-plan-path>
```

The gate reuses the shared parser `scripts/telemetry/ledger-state.mjs`; it never
re-implements the YAML subset, and it never rewrites the tracker or the
companion log.

## Automation And Validation

Prefer the narrowest validation that matches the tracker change. Record the
result as durable evidence, not as a raw transcript dump.

### Common commands

```bash
node .github/hooks/workflow-update-sync.mjs --plan=<active-plan-path> --json
node scripts/agent-customization/validate-plan-sync.mjs --json --plan=<active-plan-path>
node scripts/agent-customization/gates/phase-compression.gate.mjs --json
node scripts/agent-customization/gates/log-completion-marker.gate.mjs --json
node scripts/agent-customization/gates/stale-wip-plans.gate.mjs --json
node scripts/agent-customization/gates/slice-ledger.gate.mjs --json --plan=<active-plan-path>
node rag-index/build-index.mjs
node scripts/agent-customization/gates/cortex-index.gate.mjs --json
```

### Which command to use

- Run `workflow-update-sync.mjs` after editing an active phase-step plan when the
  next `[PLANNED]` step should advance automatically to `[WIP]`.
- Run `validate-plan-sync.mjs` when the plan's active status, README index
  entry, roadmap placement, or closure registration changed.
- Run `phase-compression.gate.mjs` after marking a phase `[DONE]` but before
  advancing to the next phase or closing the workstream.
- Run `log-completion-marker.gate.mjs` when the workstream is closing and the
  same-boundary `.logs.md` record was added or refreshed.
- Run `stale-wip-plans.gate.mjs` when a plan was closed, archived, or otherwise
  changed from active to terminal so stale top-level `[WIP]` markers do not
  survive.
- Run `slice-ledger.gate.mjs` when a closed slice or phase owns telemetry ledger
  blocks; it validates the `<Plan>.logs.md` companion ledger for that plan and
  enforces the slice-summary contract whenever the companion log declares a
  `## Slice summaries` section.
- Run `node rag-index/build-index.mjs` then `cortex-index.gate.mjs --json` after
  **any** tracker write or archive move. The `plan` and `completed-plan` families
  must report `index_fresh: true` with empty `stalePaths`.

**Descriptor-gate honesty:** `phase-compression.gate.mjs` and
`log-completion-marker.gate.mjs` are descriptor gates. In standalone mode they
return a healthy baseline and always pass. Their real enforcement is the
`VALIDATION_EVIDENCE` section of the orchestrator's structured-v1 output, not
the script exit code. Never cite a passing descriptor gate as proof that
compression or the log marker happened — cite the observed evidence.

### Validation reporting rule

- Report the command, whether it passed, and the one-line evidence or fix
  applied.
- Do not paste the entire JSON payload into the tracker unless the user asked
  for raw output preservation.
- If validation is intentionally deferred, say why and what exact next command
  remains.

### Fix-loop iteration markers

When a slice enters a fix loop (e.g., red tests, specialist REQUEST_CHANGES, or
a green-testing failure), record each iteration in the plan's `## Latest
validation evidence` section using the exact marker format:

```text
fix-loop: <slice-id> iteration <n> status=<failed|passed>
```

- Use `failed` when the iteration did not produce a green pass and the loop must
  continue.
- Use `passed` when the iteration produced a green pass; the convergence tracker
  gate resets the slice's iteration count to 0 on any `passed` marker.
- Prefix the marker with `- ` when it appears in a list under `## Latest
validation evidence`.

The `convergence-tracker.gate.mjs` gate scans this section for markers matching
the target `slice_id`, counts them, and escalates to `00-helping` when the count
exceeds 4 without a `passed` marker. Keep markers concise and durable; do not
paste full test transcripts next to them.

## RAG Fix-Packet Schema

When a slice enters a fix loop, the orchestrator MUST also append a structured
`fix_packet` block to the active `.plans.md` file. The block is the single
source of truth for the next `04-implementing` instance and is loaded via
Cortex RAG instead of being embedded in the dispatch prompt.

### Deterministic fix-packet ID

```text
fix-packet-<slice_id>-iteration-<n>
```

- `slice_id` — the slice that needs repair.
- `n` — the loop iteration (matches the `fix-loop` marker count for that slice).

Surface the ID as an HTML comment anchor directly above the YAML block:

```html
<!-- fix-packet-C2-impl-iteration-1 -->
```

### Required YAML schema

```yaml
fix_packet:
  slice_id: '<slice_id>'
  iteration: <n>
  status: FAILED | REQUEST_CHANGES | OBSERVATIONS
  goal: '<short goal slug>'
  trigger: shared-validation-gate | specialist-review | green-testing
  shared_validation_artifact: '<path/to/artifact.json>' # optional
  observations:
    - source: '<agent or gate name>'
      type: '<classification>'
      detail: '<concise, actionable observation>'
  requested_changes: # only when status is REQUEST_CHANGES
    - '<specific requested change>'
```

### Evidence section placement

Place the `fix_packet` block in one of these locations:

1. **Default**: inside `## Latest validation evidence`, immediately after the
   matching `fix-loop: <slice_id> iteration <n> status=<failed|passed>` marker.
2. **Alternative**: in a dedicated `## Fix packets` section, with a short
   reference from `## Latest validation evidence` such as
   `fix-packet-<slice_id>-iteration-<n> recorded in ## Fix packets`.

### Dispatch reference

When the orchestrator dispatches a NEW `04-implementing` instance for a fix
packet, the prompt MUST contain only the deterministic ID and a RAG load
instruction:

```text
Execute fix-packet-<slice_id>-iteration-<n>. Load context via Cortex MCP / search_context with query 'fix-packet-<slice_id>-iteration-<n>'.
```

### Update rules

- Do not create duplicate `fix_packet` blocks for the same iteration; update
  the existing block if new information arrives before the next dispatch.
- Keep observations concise and actionable. Full command transcripts belong
  in the `.logs.md` archive, not in the fix packet.
- Once the slice passes, leave the fix-packet block in place as durable
  evidence; do not delete it.

## Edge Cases And Recovery Rules

### Reopening Archived Work

- If a closed workstream needs new work, prefer reopening intentionally rather
  than silently editing the archived pair in place.
- Either move the trio back into `plans/` or create a new active tracker that
  points to the archived record in `plans/completed/`.
- Add a fresh `Handoff query`; do not reuse a stale closure-era prompt.

### Interrupted Mid-Validation State

- If edits are made but validation did not complete, keep the tracker `[WIP]`.
- State the exact missing validation command and any known blocker.
- Do not compress the frontier so aggressively that the next session has to
  rediscover what remains unverified.

### Missing Same-Boundary Log On Closure

- A plan is not fully closed until the same-boundary `.logs.md` file exists and
  records the durable done state.
- If the log is missing, create or refresh it before moving anything into
  `plans/completed/`.
- If a same-boundary `.research.md` exists for the plan, it moves with the
  tracker; leaving it behind is a half-move.

### All Phases Done But Top-Level Status Still WIP

- Treat this as a closure bug, not harmless drift.
- Fix the tracker status, refresh closure evidence, and run the
  `stale-wip-plans` gate before claiming the archive handoff is complete.
- If another plan still holds a top-level `[WIP]`, report the competing lanes
  instead of silently demoting either plan, then confirm the surviving lane
  with the orchestrator.
- After any tracker write, refresh the Cortex index and confirm the
  `cortex-index` gate reports `index_fresh: true` with empty `stalePaths`.

### Parallel Lanes Becoming Sequential Again

- When one lane finishes or becomes blocked permanently, collapse the remaining
  work back to a single explicit active frontier.
- Remove obsolete lane headings and refresh the `Handoff query` so it no longer
  implies parallel work that no longer exists.

## Feedback And Improvement Loop

When tracker work repeatedly needs the same manual cleanup, treat that as a
workflow-quality signal instead of normal operator burden.

- If tracker friction comes from missing tracker guidance, improve this skill.
- If it comes from step-packet drift, route to `phase-handoff-workflow`.
- If it comes from plan/README/Roadmap misalignment, route to
  `plan-sync-validation`.
- If a recurring tracker-system gap was fixed, record it with
  `capturing-learning-event` so future sessions inherit the lesson.
- Prefer fixing the durable tracker workflow once over repeating a local
  workaround in each new tracker.

## Recommended Active Plan Shape

For most `.plans.md` files, prefer this shape:

1. `# <Workstream name>`
2. `**Status:** [PLANNED|WIP|DONE]`
3. `## Scope`
4. `## Current state`
5. `## Coverage backlog`
6. `## Immediate next steps`
7. `## Deferred questions` when needed
8. `## Handoff query`

Not every plan needs every section, but active plans should remain compact,
forward-looking, and resumable.

## Recommended Closed Plan Shape

For terminally closed `.plans.md` files, prefer this shape:

1. `# <Workstream name>`
2. `**Status:** [DONE]`
3. `## Scope`
4. `## Final state`
5. `## Audit summary`
6. `## Reopen conditions`
7. `## Audit log`

## Recommended Log Shape

For `.logs.md` files, prefer:

1. `# <Workstream log>`
2. `**Status:** [DONE]` or `[WIP]` when still accumulating done-state records
3. short done-state entries grouped by durable milestone
4. no active TODO list unless the file is intentionally dual-purpose
5. the same boundary as the closed `.plans.md` file whenever the workstream is
   complete
6. a `## Slice summaries` section when the tracker adopts the slice-summary
   contract — the declaration IS the opt-in trigger, so it must be present
   whenever a `slice_summary:` block is present, as a REAL heading outside
   every fenced code block

## Decision Tree

```text
Flowchart summary: "Tracker action" → "Tracker state?"; "Tracker state?" → "Refresh WIP + Handoff query" (Active, work ongoing), "Compress to DONE + create .logs.md" (All phases complete), "Reopen: move back or new tracker" (Archived, needs new work); "Refresh WIP + Handoff query" → "Run sync gates"; "Compress to DONE + create .logs.md" → "Move pair to plans/completed/"; "Reopen: move back or new tracker" → "Add fresh Handoff query"; "Run sync gates"; "Move pair to plans/completed/"; "Add fresh Handoff query".
```

## Before / After Examples

**Before:**

```text
## Step 3: Implemented mutation
Ran command: npx jest --testPathPattern=src/neat/mutation
Output: PASS 42 tests, 0 failures
Coverage: 100% 100% 100% 100%
Took 3.2 seconds
Also fixed the import in line 15
And renamed the helper function
Then ran lint, all passed
```

**After:**

```text
[DONE] Step 3: Implemented mutation, coverage gate passed.
```

## Guardrails

- Do not use `[]` and `[DONE]` as a mixed progress vocabulary. Use only
  `[PLANNED]`, `[WIP]`, and `[DONE]`.
- Do not keep multiple active `[WIP]` branches in one tracker unless the user
  explicitly wants parallel active lanes **and** each lane is named, scoped, and
  resumable on its own.
- Do not bury the next-session continuation prompt in prose.
- Do not leave a `.plans.md` file without a `Handoff query` section when the
  workstream is still active.
- Do not mark a workstream `[DONE]` and stop before compressing the plan,
  adding or updating the same-boundary `.logs.md` file, moving the plan/log/research
  trio into `plans/completed/`, syncing inbound references to the archived path,
  and refreshing the Cortex index.
- Do not archive a `.plans.md` while leaving its `.logs.md` or `.research.md`
  sibling behind in `plans/`.
- Do not assume a clean validator run proves reference sync; the plan-link
  extractor drops archived paths silently. Verify by sweeping for remaining
  `plans/<Plan>.*` references.
- Do not leave more than one plan in `plans/` with a top-level `[WIP]` status.
  Report competing lanes; do not silently demote one.
- Do not report a tracker write or archive as closed without a verified
  `cortex-index` freshness result.
- Do not skip the lean telemetry review at slice or phase closure, and do not
  introduce a new ledger, collector, or subagent to satisfy it.
- Do not report an unavailable telemetry counter as `0`; unavailable is `null`
  plus a reason.
- Do not leave a stale `Handoff query` on a fully closed plan unless the user
  explicitly wants reopen guidance.
- Do not preserve detailed historical narration when compact coverage notes are
  enough to prevent re-exploration.
- Do not rewrite generated README files just to record progress; use trackers.
- Do not treat validation as optional ceremony when the tracker participates in a
  flow-aware plan or archive handoff.

## Expected Final Output

A strong tracker update should report:

- which tracker file was updated,
- whether it is now `[PLANNED]`, `[WIP]`, or `[DONE]`,
- whether the tracker uses a single active lane or named parallel lanes,
- what historical content was compressed,
- what the new active frontier is,
- whether a `Handoff query` section was added, refreshed, or intentionally
  removed because the plan was terminally closed,
- whether a same-boundary `.logs.md` file was added or refreshed,
- the four-category lean telemetry review result (failures, unavailable data,
  anomalies, optimization) with its evidence source per category,
- whether the closed tracker trio now lives in `plans/completed/`,
- whether inbound references were synced to the archived path,
- whether the Cortex index was refreshed and verified fresh
  (`index_fresh: true`, empty `stalePaths`),
- whether any workflow sync or gate command passed.
