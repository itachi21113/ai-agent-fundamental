# Step 6 — Session 3: Reflection and Replanning

## Problem addressed

Session 2 treated any successful `AgentController.run()` return as task
completion. A response can return normally while missing its task's completion
criteria. Session 3 adds an independent, evidence-based check before a result
can unlock dependent work.

## Architecture

```text
Objective -> Planner -> PlanValidator -> PlanExecutor -> TaskTracker
                                                |
                                                v
                                      Step 5 AgentController
                                                |
                                                v
                                         Task result/error
                                                |
                                                v
                                            Reflector
                                           /         \
                              CONTINUE and pass      REPLAN
                                     |                  |
                              TaskTracker         Replanner
                                                        |
                                                  PlanValidator
                                                        |
                                               ExecutionStateManager
                                                        |
                                              existing TaskTracker
```

### Responsibilities

- **Reflector** receives one task's description, expected outcome, completion
  criteria, and execution result or error. Gemini returns a structured
  `ReflectionResult` with `success`, a concise evidence summary, an optional
  issue, and a `CONTINUE`, `REPLAN`, or `FAIL` action. It neither executes tools
  nor changes runtime state and does not request private chain-of-thought.
- **Replanner** receives the current plan, completed task results, the latest
  failed/incomplete attempt, reflection, and execution history. It proposes a
  complete revised `ExecutionPlan`; it preserves the original objective and
  criteria and unchanged definitions for completed tasks. `PlanValidator`
  validates the proposal before it is returned.
- **ExecutionStateManager** validates a proposed revision and asks the existing
  `TaskTracker` to reconcile it. The manager stores the active plan, not a
  second task-status map.
- **TaskTracker** remains the sole owner of runtime statuses/results and
  readiness. Its controlled reconciliation operation preserves completed
  states/results, resets retained unfinished tasks to `PENDING`, initializes new
  tasks as `PENDING`, and removes obsolete unfinished tasks.
- **PlanExecutor** remains sequential and delegates task work only through
  Step 5's public `run(str)` interface.

## Lifecycle

For each ready task, the executor marks it `RUNNING`, delegates it to Step 5,
and sends the resulting text or exception to the Reflector. Only a successful
reflection can mark the task `COMPLETED`; only completed dependencies become
available to later tasks.

An unsuccessful reflection recommending `REPLAN` invokes the Replanner. The
revised plan is validated, then reconciled through the state manager. A
successful replan lets the executor continue; retained incomplete work becomes
eligible to run again, while completed work is not rerun. A `FAIL` decision,
reflection failure, invalid revision, reconciliation conflict, or exhausted
replanning limit leaves the outcome failed rather than treating it as success.
Independent work can continue after a task-level failure; when recovery itself
fails, remaining pending work is blocked and execution stops.

Replanning attempts are configured through the centralized `ExecutionLimits`
model and default to 3. Task attempt counts survive plan reconciliation, so
corrective plans cannot reset the retry budget.
The tracker rejects reconciliation while any task is `RUNNING`; completed
tasks cannot be removed or changed in a revised plan. The manager also prevents
the original goal or success criteria from changing.

## Structured output and errors

Planner, Reflector, and Replanner share the Gemini structured-output helper:
JSON MIME type and the corresponding Pydantic response schema are requested,
then the returned text is validated locally. A single Gemini 503 retry follows
the existing Step 4 convention. API errors, empty responses, and malformed
output become component-specific errors. Reflection or replanning failures
never silently mark a task complete or apply an invalid plan.

The shared LLM-output model omits the unsupported `additionalProperties` field
from Gemini's schema, while rejecting unknown fields locally. Runtime statuses
are not part of any LLM-generated plan or reflection schema.

## Testing

Tests mock Gemini structured responses and Step 5 execution; they cover
reflection decisions and errors, corrective plans and preservation rules,
state reconciliation, dependency safety, retry limits, and the integrated
planner-to-reflection flow.

Run the repository suite and Step 6 type check with:

```powershell
uv run pytest -q
uv run pyright src/step-6
```

Final verification for this implementation: `uv run pytest -q` completed with
250 passed; `uv run pyright src/step-6` completed with 0 errors, 0 warnings, and
0 informations.

## Limitations

- Reflection evaluates returned evidence but is not a formal proof. The
  separate Session 4 `GoalEvaluator` assesses the original objective and
  criteria; its judgment is not an independent verification of external facts.
- Plans, results, and execution history are in memory for the current run only.
- Replanning is sequential and bounded. There is no parallel work, durable
  recovery, or cross-session memory.
- A failed reflection is recorded as task failure rather than retried
  automatically.

For execution limits, final objective evaluation, structured events, and the
current complete lifecycle, see
[Session 4 integration and reliability](./session-4-integration-reliability.md).
