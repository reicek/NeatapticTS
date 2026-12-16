# Neat Racing Voxel Racer log

## Slice summaries

```yaml
slice_summary:
  slice_id: 'P5-S30-repin'
  outcome: 'partial'
  decisions:
    - 'The tool_executions counter of 813 is MEASURED from the repository observation ledger - 813 rows carry this slice id, 789 completed and 24 failed, over 19 distinct sessions, with the observation sequence range 3485 to 7021 - and it is the SLICE-ID-SCOPED LIFETIME count, NOT a dispatch-window count.'
    - 'The duration_ms counter is UNAVAILABLE - the dispatch record of this slice carries a monotonic start base and NO end stamp, and the monotonic bases of the lane are not on one comparable clock - so the duration is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - every dispatch record of this lane carries a null delivered-token count - so the value is reported as null with this reason and NEVER as zero.'
    - 'The outcome is partial, and that is a JUDGEMENT read off the tracker status tokens - the slice ran and the independent verification verdict is still blocked, with the green-light marker at plans/neatracing-voxel-racer.plans.md:833 reading NOT GRANTED - so pass would be false and fail would be untrue.'
    - 'The boundary this summary carries is Step 30 - the smooth drift lane - whose slices row names this slice id at plans/neatracing-voxel-racer.plans.md:578, whose status row at :580 is the planned marker, and whose lane status record at :829 names this slice id as the active boundary.'
    - 'Step 30A - the browser crossing contract re-base - is the planned step at plans/neatracing-voxel-racer.plans.md:650 and sits behind the Step 30 dependency, and its own slice id carries its own summary in this same set, so that boundary stays recoverable from the compacted log alone.'
    - 'Step 31 - the traction law, 100 percent normally and falling with the speed and the tightness - owns no slice and is carried here as a decision at plans/neatracing-voxel-racer.plans.md:328, so a reader of the compacted log alone can open the tracker at the right line.'
    - 'Step 32 - the docs-regen packet for the Phase-5 modules - owns no slice and is carried here as a decision at plans/neatracing-voxel-racer.plans.md:329, so a reader of the compacted log alone can open the tracker at the right line.'
    - 'The next two step boundaries - Step 31 and Step 32 - are carried in these decisions and NOT as slices, because a planned step-only boundary owns no slice and inventing one would change the tracker contract of this lane.'
    - 'The narrative body of this log was replaced wholesale by the compaction, so the ten tracker-to-log batch pointers of this lane - the batches 164, 166, 167, 168, 169, 179, 183, 186, 188 and 189 - now point into the removed body; the re-pointing is owned by the racer lane and the disclosure is recorded in the telemetry lane closure record.'
    - 'This compacted set carries the six Phase-5 slice ids of the step map only; the four other Phase-5 ids of the observation ledger - P5-S27A-green, P5-S27A-overlay, P5-S27A-red and the degenerate id 11 - are NOT summarized here, so their observed executions are disclosed as lost and are never carried into another slice counter.'
  duration_ms: null
  context_tokens: null
  tool_executions: 813
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:578 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:580 - the status row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:829 - the lane status record that names this slice id as the active boundary'
    - 'plans/neatracing-voxel-racer.plans.md:833 - the green-light marker reading NOT GRANTED'
    - 'plans/neatracing-voxel-racer.plans.md:276 - the Phase-5 step map'
    - 'plans/neatracing-voxel-racer.plans.md:328 - Step 31, the traction law'
    - 'plans/neatracing-voxel-racer.plans.md:329 - Step 32, the docs-regen packet'
    - 'plans/neatracing-voxel-racer.plans.md:387 - the Step 30 heading'
    - 'plans/neatracing-voxel-racer.plans.md:650 - Step 30A, the browser crossing contract re-base'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger the 813 executions were counted from'
    - 'logs/slice-ledger/dispatch/neatracing-voxel-racer__P5-S30-repin.json - the dispatch record that carries the null delivered-token count and the monotonic start base with no end stamp'
    - 'plans/neatracing-voxel-racer.logs.md:43693 - the operative-state record of the pause close-out'
```

```yaml
slice_summary:
  slice_id: 'P5-S30-red'
  outcome: 'pass'
  decisions:
    - 'The outcome is pass, and that is a JUDGEMENT read off the tracker status token of this slice - the row at plans/neatracing-voxel-racer.plans.md:532 records the red lane as authored and done - so the value maps the tracker own token and is never a copy of the observation ledger vocabulary.'
    - 'The duration_ms counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so there is no start base and no end stamp to measure a window from - and it is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so no delivered-token count was ever captured for it - and it is reported as null with this reason and NEVER as zero.'
    - 'The tool_executions counter is UNAVAILABLE - the observation ledger carries zero rows for this slice id, because this slice ran before the ledger covered it - and it is reported as null with this reason and NEVER as zero, and never with the counter of another slice.'
  duration_ms: null
  context_tokens: null
  tool_executions: null
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:530 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:532 - the status row that records the red lane as authored and done'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger that carries zero rows for this slice id'
```

```yaml
slice_summary:
  slice_id: 'P5-S30-damping'
  outcome: 'pass'
  decisions:
    - 'The outcome is pass, and that is a JUDGEMENT read off the tracker status token of this slice - the row at plans/neatracing-voxel-racer.plans.md:555 records the green verdict as OK for the damping law and for its re-pin - so the value maps the tracker own token and is never a copy of the observation ledger vocabulary.'
    - 'The duration_ms counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so there is no start base and no end stamp to measure a window from - and it is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so no delivered-token count was ever captured for it - and it is reported as null with this reason and NEVER as zero.'
    - 'The tool_executions counter is UNAVAILABLE - the observation ledger carries zero rows for this slice id, because this slice ran before the ledger covered it - and it is reported as null with this reason and NEVER as zero, and never with the counter of another slice.'
  duration_ms: null
  context_tokens: null
  tool_executions: null
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:553 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:555 - the status row that records the green verdict as OK for the damping law and for its re-pin'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger that carries zero rows for this slice id'
```

```yaml
slice_summary:
  slice_id: 'P5-S30-slip'
  outcome: 'skipped'
  decisions:
    - 'The outcome is skipped because this slice never ran - the tracker status row at plans/neatracing-voxel-racer.plans.md:599 is the planned marker - so it took no decision of its own, and this summary says so instead of inventing a count.'
    - 'The duration_ms counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so there is no start base and no end stamp to measure a window from - and it is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so no delivered-token count was ever captured for it - and it is reported as null with this reason and NEVER as zero.'
    - 'The tool_executions counter is UNAVAILABLE - the observation ledger carries zero rows for this slice id - and it is reported as null with this reason and NEVER as zero, and never with the counter of another slice.'
    - 'The visible rear-slip work is therefore a boundary the paused lane still owes, and it stays recoverable from this summary rather than from the removed narrative body.'
  duration_ms: null
  context_tokens: null
  tool_executions: null
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:597 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:599 - the status row that carries the planned marker'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger that carries zero rows for this slice id'
```

```yaml
slice_summary:
  slice_id: 'P5-S30-green'
  outcome: 'skipped'
  decisions:
    - 'The outcome is skipped because this slice never ran - the tracker status row at plans/neatracing-voxel-racer.plans.md:618 is the planned marker - so it took no decision of its own, and this summary says so instead of inventing a count.'
    - 'The duration_ms counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so there is no start base and no end stamp to measure a window from - and it is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so no delivered-token count was ever captured for it - and it is reported as null with this reason and NEVER as zero.'
    - 'The tool_executions counter is UNAVAILABLE - the observation ledger carries zero rows for this slice id - and it is reported as null with this reason and NEVER as zero, and never with the counter of another slice.'
    - 'The Step-30 validation lane is therefore still open, and it stays recoverable from this summary rather than from the removed narrative body.'
  duration_ms: null
  context_tokens: null
  tool_executions: null
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:616 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:618 - the status row that carries the planned marker'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger that carries zero rows for this slice id'
```

```yaml
slice_summary:
  slice_id: 'P5-S30A-crossing-rebase'
  outcome: 'skipped'
  decisions:
    - 'The outcome is skipped because this slice never ran - the tracker status row at plans/neatracing-voxel-racer.plans.md:731 is the planned marker - so it took no decision of its own, and this summary says so instead of inventing a count.'
    - 'The duration_ms counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so there is no start base and no end stamp to measure a window from - and it is reported as null with this reason and NEVER as zero.'
    - 'The context_tokens counter is UNAVAILABLE - no dispatch record of this slice id exists in the repository, so no delivered-token count was ever captured for it - and it is reported as null with this reason and NEVER as zero.'
    - 'The tool_executions counter is UNAVAILABLE - the observation ledger carries zero rows for this slice id - and it is reported as null with this reason and NEVER as zero, and never with the counter of another slice.'
    - 'The Step 30A crossing re-base sits behind the Step 30 dependency, and it stays recoverable from this summary rather than from the removed narrative body.'
  duration_ms: null
  context_tokens: null
  tool_executions: null
  evidence:
    - 'plans/neatracing-voxel-racer.plans.md:729 - the slices row of this slice id'
    - 'plans/neatracing-voxel-racer.plans.md:731 - the status row that carries the planned marker'
    - 'plans/neatracing-voxel-racer.plans.md:650 - the Step 30A heading'
    - 'logs/slice-ledger/tool-executions.jsonl - the observation ledger that carries zero rows for this slice id'
```

## Compaction accounting

- bytes_before: 11635036
- bytes_after: 12523
- lines_before: 46489
- lines_after: 139
