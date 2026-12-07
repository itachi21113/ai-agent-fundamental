# Session 1 — Agent Fundamentals and Agency

## 1. What is an AI Agent?

An AI agent is a system that uses an AI model to interpret information, make decisions, select actions, and interact with an environment to accomplish a user-defined objective.

An LLM alone is not necessarily an agent.

An agent is a larger system consisting of a model, capabilities, an execution environment, and an interaction mechanism.

### Core components

| Component        | Responsibility                                 |
| ---------------- | ---------------------------------------------- |
| Objective        | Defines what the system must accomplish        |
| Model            | Interprets information and makes decisions     |
| Capabilities     | Provides tools and abilities                   |
| Environment      | External system with which the agent interacts |
| Observations     | Information received from the environment      |
| Execution system | Executes actions and manages control flow      |

## 2. High-Level Agent Architecture

```text
             USER
               |
               v
           OBJECTIVE
               |
               v
          AGENT CORE
               |
               v
              LLM
               |
               v
         SELECT ACTION
               |
               v
         TOOL EXECUTOR
               |
               v
          ENVIRONMENT
               |
               v
          OBSERVATION
               |
               v
              LLM
               |
          +----+----+
          |         |
       CONTINUE   FINISH
```

The model makes decisions based on the objective and available information.

The execution system carries out actions and returns observations to the model.

## 3. Model, Capabilities and Environment

### Model — Brain

Responsible for:

- Understanding objectives.
- Interpreting context.
- Making decisions.
- Selecting actions.
- Determining subsequent steps.

### Tools — Capabilities

Tools enable the agent to interact with external systems.

Examples:

- Web search.
- Calculator.
- Python execution.
- Database queries.
- File operations.
- External APIs.

A tool is an implemented capability. An action is an operation the agent decides to perform.

### Environment

The external context in which the agent operates.

Examples:

- Internet.
- Database.
- Filesystem.
- Browser.
- External applications.

### Important distinction

The model does not automatically have access to external capabilities.

The surrounding execution system must provide and execute those capabilities.

## 4. Agency Spectrum

Agency represents how much control an AI model has over a system's actions and execution.

| Level | System               | Characteristics                        |
| ----- | -------------------- | -------------------------------------- |
| 0     | Simple LLM processor | Generates responses                    |
| 1     | Router               | Selects predefined execution paths     |
| 2     | Tool caller          | Selects and invokes tools              |
| 3     | Multi-step agent     | Dynamically selects subsequent actions |
| 4     | Multi-agent system   | Coordinates multiple agents            |

These levels are representative stages of increasing agency, not universal classifications.

### Important observation

Model intelligence and agency are different properties.

A powerful LLM does not automatically make a system highly agentic.

The degree of model-directed control over execution is more important.

## 5. Reasoning and Planning

Reasoning:
Interpreting information and making decisions.

Planning:
Determining steps that can accomplish an objective.

Execution:
Actually performing those steps.

These responsibilities work together in agent systems.

An agent does not necessarily need to generate a complete plan before execution. It can also decide incrementally based on observations.

## 6. Five-System Architectural Comparison

| Dimension      | Gemini Chatbot      | RAG Application                | Calculator Application                         | Multi-step Agent            | Coding Agent                  |
| -------------- | ------------------- | ------------------------------ | ---------------------------------------------- | --------------------------- | ----------------------------- |
| LLM control    | Response generation | Response generation            | Tool selection and arguments                   | Dynamic action selection    | Dynamic development decisions |
| Python control | Application flow    | Retrieval and application flow | Tool execution                                 | Execution and orchestration | File operations and execution |
| Tools          | No external tools   | Retrieval capability           | Calculator                                     | Multiple tools              | Multiple development tools    |
| Execution      | Predefined          | Usually predefined             | Usually predefined around a single interaction | Dynamic                     | Dynamic                       |
| Agency         | Very low            | Low                            | Low to moderate                                | High                        | High                          |

These classifications describe representative implementations. RAG applications and calculator applications can also be integrated into more agentic architectures.

### System 1 — Basic Gemini Chatbot

Python sends a request to Gemini and displays the generated response.

The model controls response generation, while Python controls the application flow.

### System 2 — RAG Application

Python retrieves relevant information from an external knowledge base and supplies it to the model.

Having access to an external knowledge base does not automatically make an application an agent.

Retrieval can follow a completely predefined execution path.

### System 3 — Calculator Application

The LLM can select a calculator function and provide arguments.

Python executes the calculation and returns the result.

A single tool interaction does not automatically establish autonomous agent behaviour.

### System 4 — Multi-step Agent

The model dynamically selects actions based on the objective and previous observations.

It can repeat actions, gather additional information, and decide when to finish.

### System 5 — Autonomous Coding Agent

The model can inspect files, propose modifications, execute tests, observe failures, and decide subsequent actions.

It demonstrates a feedback-driven execution process.

Its autonomy must still be bounded by permissions and execution limits.

## 7. Engineering Observations

1. An LLM application is not automatically an agent.
2. External knowledge access does not automatically create agency.
3. Tools provide capabilities; actions represent decisions to use those capabilities.
4. The model makes decisions, while the execution runtime performs actions.
5. Feedback from the environment enables iterative behaviour.
6. More autonomy introduces additional complexity and failure possibilities.
7. Greater model intelligence does not necessarily imply greater agency.
8. A simpler predefined workflow can be preferable to an autonomous agent.

## 8. Key Takeaway

An AI agent is not simply an LLM connected to tools.

The defining architectural characteristic is model-directed, iterative interaction with an environment to accomplish an objective.

## References

- Hugging Face Agents Course — Unit 1: What is an Agent?
- Anthropic — Building Effective Agents.
