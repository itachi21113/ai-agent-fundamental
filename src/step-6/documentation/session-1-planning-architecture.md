# Step 6 — Session 1: Planning Architecture

## 1. Purpose

Step 5 provides an iterative agent loop that can call tools, process observations, and continue across multiple model/tool interactions. It is an execution capability.

Step 6 adds explicit goal management: convert a user objective into a structured plan, track task progress, and determine whether the objective has been achieved.

The planning layer must orchestrate the existing Step 5 controller rather than reimplement tool calling.

## 2. Design goals

- Convert a high-level objective into a finite set of clear, executable tasks.
- Represent task outputs, completion conditions, and dependencies explicitly.
- Validate a proposed plan before execution.
- Select only tasks whose prerequisites have completed.
- Track task state independently of the Step 5 controller.
- Keep planning, orchestration, and tool execution responsibilities separate.
- Make the design testable with deterministic Python logic around LLM-generated plans.

## 3. Non-goals for this session

- Implementing the planner or executor.
- Reflection, automatic replanning, or recovery strategies (Session 3).
- Persistent or cross-session memory.
- Multi-agent orchestration, agent frameworks, or parallel task execution.
- Replacing or substantially refactoring Step 5.

## 4. Core concepts

### Objective

The user's desired outcome. It should be represented clearly enough to guide planning and final goal evaluation.

### Plan

A finite, ordered collection of tasks and their dependency relationships. The initial design uses upfront planning: the planner proposes the complete plan before execution begins.

### Task

A bounded unit of work with a clear description, expected output, completion criteria, dependencies, and execution status.

### Dependency

A prerequisite relationship. If task B depends on task A, B is not eligible to execute until A is completed.

### Readiness vs completion

A task is **ready** when all its dependencies are completed. A task is **completed** only after its result satisfies its completion criteria. Readiness is derived from dependencies; it need not be stored as a permanent status.

## 5. Target architecture and responsibilities

```text
User Objective
     |
     v
   Planner --------------> Structured Plan
                                  |
                                  v
                            Plan Validator
                                  |
                                  v
                            Plan Executor <------> Task Tracker
                                  |
                                  v
                         Step 5 AgentController
                                  |
                                  v
                           Tool execution
                                  |
                                  v
                         Task execution result
                                  |
                                  v
                    Completion assessment / status update
                                  |
                                  v
                       Continue or finish plan
```

### Planner

- Receives the user objective and relevant constraints.
- Produces a structured plan containing tasks and dependencies.
- Does not execute tools or maintain runtime task state.
- The planner's output is a proposal, not trusted input.

### Plan Validator

- Validates structural correctness before any task is executed.
- Checks unique task IDs, valid dependency references, no self-dependencies, no dependency cycles, and required task fields.
- Checks that the plan is non-empty and has a coherent objective.
- Rejects invalid plans rather than silently repairing them in the first implementation.

### Plan Executor

- Owns the orchestration loop for the plan.
- Asks the Task Tracker which pending tasks are ready.
- Selects a ready task and delegates its bounded instruction to Step 5.
- Receives the execution result and coordinates completion assessment and state updates.
- Does not know tool-specific details.

### Task Tracker

- Maintains the in-memory plan execution state for the current run.
- Tracks task statuses and execution results.
- Determines readiness from dependency states.
- Prevents a task from running while prerequisites are incomplete.
- Does not decide how a task is performed.

### Step 5 AgentController

- Remains the tool-capable execution engine.
- Receives one selected task as its request.
- Uses the existing tool adapter, parser, dispatcher, formatter, and tool executor.
- Returns an execution result to the planning layer.
- Does not own the overall plan or decide which plan task comes next.

## 6. Initial task representation

The following is a conceptual schema for the planning layer. Exact Pydantic types and implementation details are deferred to Session 2.

| Field | Meaning |
|---|---|
| `id` | Unique identifier within the plan |
| `description` | Specific work the agent must perform |
| `depends_on` | IDs of prerequisite tasks; empty when there are none |
| `expected_output` | Description of the result this task should produce |
| `completion_criteria` | Observable conditions required to mark the task complete |
| `status` | Runtime state maintained by the Task Tracker |

Example:

```json
{
  "id": "research_framework_a",
  "description": "Research framework A using reliable sources.",
  "depends_on": ["identify_frameworks"],
  "expected_output": "A concise research summary with source references.",
  "completion_criteria": [
    "Core features are identified",
    "Primary use cases are identified",
    "Reliable sources are recorded"
  ],
  "status": "pending"
}
```

The objective, deliverable, constraints, and overall success criteria belong to the plan-level specification rather than being redundantly copied into every task.

## 7. Task status lifecycle

Initial statuses:

- `pending`: Not yet executed; may still have unmet dependencies.
- `running`: Currently being executed.
- `completed`: Execution result satisfies the task's completion criteria.
- `failed`: Execution or completion assessment failed.
- `blocked`: The task cannot proceed because a prerequisite or required condition cannot be resolved.

Readiness is derived: a pending task is ready when every task in `depends_on` is completed. A task with unmet dependencies remains pending; `blocked` is reserved for an explicitly unresolvable dependency or condition.

A successful Step 5 response alone does not prove task completion. The result must be checked against the task's completion criteria. The exact completion-assessment mechanism is to be designed in Session 3; Session 2 may begin with a simple explicit assessment contract.

## 8. Example plan and dependency graph

Objective: Research three Python agent frameworks, compare their features and use cases, and recommend one.

Plan-level deliverable: A comparison report with a justified recommendation.

```text
identify_frameworks
      |       |       |
      v       v       v
 research_A research_B research_C
      |       |       |
      +-------+-------+
              |
              v
        compare_frameworks
              |
              v
       make_recommendation
```

The three research tasks can become ready after framework identification is complete. The comparison task becomes ready only after all three research tasks are completed. The recommendation follows the comparison.

The first implementation will execute one ready task at a time. Parallel task execution is explicitly out of scope.

## 9. Plan execution flow

1. Receive the user objective.
2. Ask the Planner for a complete structured plan.
3. Validate the plan; reject it if structural checks fail.
4. Initialize the Task Tracker with all tasks in the pending state.
5. Find pending tasks whose dependencies are all completed.
6. Select one ready task and mark it running.
7. Send the task description and relevant context to Step 5 AgentController.
8. Assess the returned result against the task's completion criteria.
9. Mark the task completed, failed, or blocked as appropriate, and retain its result.
10. Repeat while executable work remains.
11. When no pending or running tasks remain, perform an overall objective check and produce the final result or report that the objective was not fully achieved.

If pending tasks remain but none are ready, the plan is stalled (for example, because of a dependency problem); the executor must not loop indefinitely. Failure handling, retries, reflection, and replanning policies are deferred to later sessions.

## 10. Upfront planning decision

**Decision: generate the complete initial plan before execution.**

Why this is the default for this project:

- Dependencies are visible and can be validated before side effects occur.
- The executor can track progress against a stable plan.
- The plan can be inspected and tested independently of execution.
- It creates a clear baseline for the reflection and replanning work in Session 3.

Trade-off: the initial plan may become unsuitable after new information or failures. We accept this limitation for the first version; later replanning can revise the remaining work while preserving completed work.

## 11. Boundaries with existing Step 5

Step 6 should call the public `AgentController.run(task_request)` interface (or a small result wrapper introduced during implementation). It should not directly access Step 5 internals such as Gemini history, parser, dispatcher, formatter, or tool registry.

Step 5 remains independently usable and its existing behaviour should remain covered by its tests. Step 6 owns the plan-level control flow; Step 5 owns the tool interaction loop for a single task.

## 12. Session 1 decisions summary

| Question | Decision |
|---|---|
| How is a complex objective handled? | Decompose it into bounded tasks |
| When is the initial plan generated? | Upfront, before execution |
| How are dependencies represented? | Task IDs in `depends_on` |
| How is plan correctness checked? | A Plan Validator checks structure and dependency graph |
| Who chooses the next task? | Plan Executor |
| Who tracks task state? | Task Tracker |
| Who performs an individual task? | Existing Step 5 AgentController |
| What makes a task complete? | Its observable completion criteria are satisfied |
| Is execution parallel? | No; one ready task at a time in the first version |
| Is replanning included now? | No; Session 3 |

## 13. Session 1 completion criteria

- [x] Distinguish objective, plan, task, dependency, readiness, and completion.
- [x] Define Planner, Plan Validator, Plan Executor, Task Tracker, and Step 5 boundaries.
- [x] Define the conceptual task representation.
- [x] Define dependency validation and task readiness.
- [x] Define the task lifecycle and high-level execution flow.
- [x] Record the upfront-planning decision and its trade-off.
- [x] Keep implementation, reflection, replanning, and parallel execution out of Session 1.
