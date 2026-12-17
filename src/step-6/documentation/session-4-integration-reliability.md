# Step 6 — Session 4: Integration and Reliability

## Architecture

Session 4 completes the objective-to-summary lifecycle while continuing to
reuse Step 5's `AgentController`. Step 6 does not implement tool dispatch or a
second agent loop.

| Component | Responsibility |
| --- | --- |
| `Planner` | Ask the configured Gemini client for an `ExecutionPlan` using structured JSON output. |
| `PlanValidator` | Deterministically validate plan goals, criteria, task IDs, dependencies, and cycles. |
| `ExecutionLimits` | Bound task attempts, corrective replanning, reflection cycles, and elapsed execution time. |
| `PlanExecutor` | Coordinate planning, sequential task execution, reflection, replanning, state reconciliation, evaluation, and termination. |
| `TaskTracker` | Sole owner of task statuses, results, errors, attempt counts, and dependency readiness. |
| Step 5 `AgentController` | Execute one delegated task through its existing tool-calling workflow. |
| `Reflector` / `Replanner` | Assess an individual task result and, when needed, propose a validated corrective plan. |
| `GoalEvaluator` | Assess the original objective and its success criteria against final execution evidence. |
| `ExecutionRecorder` | Timestamp and log structured lifecycle events held in the final summary. |

```text
Objective -> Planner -> Pydantic schema -> PlanValidator
    -> PlanExecutor -> TaskTracker -> Step 5 AgentController
    -> Reflector -> [Replanner -> PlanValidator -> StateManager]
    -> GoalEvaluator -> ExecutionSummary + execution events
```

## Models and separation of concerns

- `ExecutionPlan` and `PlanStep` contain only the plan definition. The
  deterministic validator requires a non-empty goal and success criteria,
  unique criteria and task IDs, non-empty IDs, valid non-self dependencies,
  no duplicate dependencies, and an acyclic dependency graph.
- `TaskStatus` and `TaskState` are runtime-only. The tracker initializes tasks
  as `PENDING`, increments `attempt_count` when starting an attempt, and owns
  every status transition. LLM-generated schemas do not contain task statuses.
- `GoalEvaluation` reports `SUCCESS`, `PARTIAL_SUCCESS`, or `FAILURE`, a concise
  evidence summary, each original criterion's disposition, and remaining work.
  The evaluator rejects incomplete criterion coverage and rejects `SUCCESS`
  when any task is unresolved, any criterion is unsatisfied, or work remains.
- `ExecutionSummary` carries the original objective, final plan and task
  states, goal outcome/evaluation, execution ID, termination reason/message,
  failure category, and ordered event history. `all_tasks_completed` reports
  only task completion; overall success is the separate `outcome`.
- `ExecutionEvent` captures the event type, UTC timestamp, execution ID,
  optional task/status/failure category, message, and error. Events are logged
  through Python's standard logging and kept in memory for this run.

## Gemini structured-output integration

The initial Planner, task Reflector, Replanner, and final GoalEvaluator use the
repository's configured Google Gen AI client and shared structured-output
helper. Requests specify JSON MIME type and the Pydantic response schema.
Responses are validated locally; API failures, empty responses, and malformed
or schema-incompatible JSON are surfaced as component errors. The shared helper
uses the existing one-time 503 retry convention. Neither the Planner nor the
GoalEvaluator executes tools.

The evaluator receives the **original objective and criteria**, the final
validated plan, final task states/results, and event history. A successful task
reflection is not treated as proof that the original objective was achieved.

## Execution lifecycle and limits

`PlanExecutor.run(objective)` records the start, asks Planner for a plan,
validates it, and selects ready tasks sequentially through `TaskTracker`. It
includes the objective, success criteria, task instructions, and completed
dependency results in the request passed to Step 5. Returned results and
exceptions go through task reflection; completed dependencies alone unlock
dependent tasks. Incomplete results may invoke bounded corrective replanning.
Revised plans must preserve the original objective and criteria, and
reconciliation cannot modify or remove completed task definitions/results.

`ExecutionLimits` defaults:

| Limit | Default |
| --- | ---: |
| `max_task_attempts` | 3 |
| `max_replanning_attempts` | 3 |
| `max_reflection_cycles` | 30 |
| `max_execution_duration_seconds` | 600 |

Limits are checked before starting work and before final evaluation; duration
is also checked after synchronous planning, task execution, and corrective
replanning calls return. Exhausted task-attempt and replanning budgets fail
the affected task while still allowing runnable independent tasks to proceed.
Exhausted global reflection or duration limits block pending work. Calls
already in progress cannot be cancelled by this synchronous implementation.

The final evaluator runs after task processing when a valid plan and tracker
exist and the duration budget permits. Its result becomes the summary's
objective-level outcome. If evaluation fails, the summary reports `FAILURE`,
the error category, and a `GOAL_EVALUATION_FAILED` termination reason rather
than silently substituting task completion for goal success.

## Failure handling and observability

The summary and event stream distinguish model/API failures, invalid
structured responses, invalid plans, task execution failures, incomplete task
outcomes, invalid revised plans, state reconciliation failures, execution
limits, goal-evaluation failures, and unexpected internal errors. Termination
reasons include initial planning/validation failure, exhausted limits, no
executable tasks, replanning/reconciliation failure, evaluation failure,
internal error, and normal goal evaluation.

Examples of events include `PLAN_CREATED`, `PLAN_VALIDATED`, `TASK_STARTED`,
`TASK_EXECUTED`, `TASK_REFLECTED`, `TASK_COMPLETED`, `TASK_FAILED`,
`TASK_BLOCKED`, `REPLAN_REQUESTED`, `PLAN_UPDATED`, `GOAL_EVALUATED`, and
`EXECUTION_TERMINATED`. They are scoped to one generated execution ID. No
execution data is persisted across runs.

## Testing

Tests use mocked Gemini structured responses and a mocked Step 5 controller;
they do not require live Gemini calls. Coverage includes plan validation,
task-attempt preservation and limits, reflection/replanning, sequential
dependency ordering, blocked tasks, final criterion coverage, independent
goal outcomes, failure classifications, duration handling, internal errors,
and event ordering.

Run the full suite and the Step 6 type check from the repository root:

```powershell
uv run pytest -q
uv run pyright src/step-6
```

**Verification results:** `uv run pytest -q` completed with 271 passed;
`uv run pyright src/step-6` completed with 0 errors, 0 warnings, and 0
informations; `git diff --check` passed. The live demo was not run because
`GEMINI_API_KEY` is not set in the environment.

## Practical assignment and known limitations

Configure `GEMINI_API_KEY` (for example in a root `.env` file), then run:

```powershell
uv run python src\step-6\run_planning_demo.py
```

The demo generates a plan for the Pune weather/exercise objective at runtime,
executes it through Step 5, and prints the final structured summary. It exits
with an error if the objective outcome is not `SUCCESS`.

The final outcome is still a model evaluation of supplied evidence, not a
formal proof or independent validation of live facts. The implementation is
synchronous, sequential, and in-memory; it does not cancel in-flight Gemini or
Step 5 requests, persist events/state, run parallel tasks, or automatically
replan when all tasks completed but the final goal evaluator reports a partial
or failed outcome. Successful task execution also does not necessarily prove
that every task's completion criteria were fully satisfied; advanced outcome
evaluation is outside this session's scope.
