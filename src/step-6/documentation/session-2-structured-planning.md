# Step 6 — Session 2: Structured Planning and Execution

## Architecture

Step 6 adds an upfront planning layer over the existing Step 5 `AgentController`.
The planner generates a plan, the validator checks its dependency graph, the
executor selects ready tasks sequentially, and the tracker stores runtime state.
The executor delegates each task through the controller's public `run(str)`
method; Step 6 does not implement tool calling.

## Models and component responsibilities

- `PlanStep` describes a task with its ID, description, expected outcome,
  completion criteria, and prerequisite task IDs.
- `ExecutionPlan` contains the overall goal, success criteria, and task list.
- `TaskStatus` and `TaskState` are runtime-only types. Tracker-created states
  begin at `PENDING`; Gemini is not asked to generate statuses.
- `ExecutionSummary` (in `execution.schemas`) returns the original objective,
  final plan, task states, overall outcome, termination details, and execution
  events. Its `all_tasks_completed` property describes task completion only;
  it does not imply overall objective success.
- `Planner` requests JSON structured as `ExecutionPlan` and validates the
  response locally with Pydantic.
- `PlanValidator` deterministically checks task IDs, dependencies, and cycles.
- `TaskTracker` enforces task transitions and derives readiness from dependency
  states.
- `PlanExecutor` processes one ready task at a time through Step 5.

## Data flow and Gemini structured output

The planner accepts a non-empty user objective and asks the configured Gemini
client for JSON using `response_mime_type="application/json"` and
`response_schema=ExecutionPlan`. It parses the returned JSON with
`ExecutionPlan.model_validate_json`; it never executes tools or changes task
status. The plan validator must accept the result before execution. The Gemini
schema omits `additionalProperties`, which this API rejects; local Pydantic
validation still rejects unknown fields, including runtime statuses.

During execution, each controller request includes the overall objective and
success criteria, task instructions, expected outcome, completion criteria,
and results from completed dependencies. The tracker chooses the next eligible
step according to plan order. Session 3 extends this flow: the Reflector
evaluates each controller result before the task can become `COMPLETED`. An
unsatisfactory result can trigger validated replanning; an exception is also
sent to the Reflector. Failed work is never used as a completed dependency.

## Validation and lifecycle

Plan validation rejects an empty step list, blank goal or criteria, duplicate
criteria, blank or duplicate task IDs, unknown/self/duplicate dependency
references, and cycles. A depth-first graph walk detects circular dependencies.

Allowed transitions are `PENDING -> RUNNING -> COMPLETED|FAILED` and
`PENDING -> BLOCKED`. A task cannot start until every dependency is completed.
After a validated replan, the state manager may reset retained non-completed
tasks to `PENDING`; a running task cannot be reconciled.
If pending tasks remain but no task can be selected, the executor blocks the
remaining pending tasks instead of looping indefinitely.

The Reflector evaluates observable result evidence against each task's
completion criteria. A successful controller return alone is not sufficient.
The summary retains the original success criteria and reports whether all
active-plan tasks passed reflection; it is not a separate overall-goal assessor.

## Error handling and limitations

- Gemini API errors, empty responses, and malformed/incomplete structured JSON
  are surfaced as `PlanningError`; a Gemini 503 is retried once.
- Invalid plans raise `PlanValidationError` before the executor delegates work.
- Reflection failures and unrecoverable controller outcomes are recorded as
  failed; dependent tasks are blocked, and independent tasks can continue.
- Task attempts, replanning attempts, reflection cycles, and elapsed execution
  time are bounded by `ExecutionLimits`. Invalid plans or reconciliation
  conflicts are not applied and stop further execution.
- The final `GoalEvaluator` assesses the original objective and success
  criteria separately from task reflection. Task completion is not proof of
  objective success.
- Structured lifecycle events are logged and retained in the in-memory
  `ExecutionSummary`.
- Task state and results exist only in memory for one execution.
- There is no parallel execution or persistent state.
- The practical demo requires a configured `GEMINI_API_KEY` and available
  existing tools/services. It calls Gemini for both plan generation and task
  execution.

## Tests

The Step 6 unit tests mock Gemini and Step 5 execution. Run them with:

```powershell
uv run pytest -q
uv run pyright src/step-6
```

Validation performed for this implementation: `uv run pytest -q` completed with
250 passed; `uv run pyright src/step-6` completed with 0 errors, 0 warnings, and
0 informations.

## Run the practical assignment

From the repository root, configure `GEMINI_API_KEY` (for example in `.env`)
and run:

```powershell
uv run python src\step-6\run_planning_demo.py
```

The demo uses the objective: “Research the weather conditions in Pune, identify
the temperature, and explain whether the conditions are suitable for outdoor
exercise.” Its task decomposition is generated by Gemini, not hardcoded.
