# AI Assistant Harness

AI Assistant Harness is a small Python library for testing conversational AI
assistants. It is for assistants that answer questions and use read tools. It
is not a coding-agent harness.

The harness separates provider output from application decisions. A provider
may interpret a turn, select a skill, propose a plan, and draft a response.
The application owns identity, session ownership, tool allowlists, citation
checks, safety rules, response states, and audit events.

## Scope

The default harness supports:

- single-turn and multi-turn conversations;
- explicit session state and small session memory;
- follow-up question resolution;
- skill selection and required response sections;
- validated read-tool plans;
- deterministic no-evidence, conflict, restriction, and confidence rules;
- direct and indirect prompt-injection handling;
- grounded, partial, clarification, refusal, and escalation responses;
- deterministic JSONL evaluation of status, skill, safety, tools, follow-ups,
  citations, actions, and baseline regressions.

The harness does not own customer identity or permission policy. A consuming
application supplies a trusted principal and a permission-aware tool.

## Module map

| Module | Responsibility |
| --- | --- |
| `context.py` | Compile bounded provider context. Label trusted and untrusted blocks. |
| `memory.py` | Select and update small session memory. Reject instruction-like topics. |
| `skills.py` | Register skills and expose configured response contracts. |
| `tools.py` | Validate tool arguments and typed tool results. |
| `permission.py` | Authorize each planned tool call before invocation. |
| `loops.py` | Execute bounded plan steps and stop on a denied call. |
| `verification.py` | Check required sections and citation support. |
| `rules.py` | Detect injection and apply deterministic safety rules. |
| `audit.py` | Write structured identity, action, and outcome events. |
| `recovery.py` | Map response states to explicit next actions. |
| `state.py` | Own principal-bound session storage and history. |
| `harness.py` | Coordinate the modules for one conversation turn. |
| `evaluation_contracts.py` | Define versioned case, trace, manifest, and report models. |
| `evals.py` | Run cases, score traces, apply hard gates, and compare baselines. |

The evaluation core is provider-neutral. It defines versioned case and trace
contracts, a deterministic runner, metric aggregation, hard gates, and
baseline comparison. The consuming application owns its adapter, fixtures,
cases, and workflow expectations.

## Why this repository exists

The enterprise project needs a reusable conversation boundary. Its retrieval
service should be a tool inside that boundary, not a second assistant flow.
This repository keeps the boundary independent from the enterprise fixture,
retrieval index, and model provider.

The default provider is deterministic. It needs no model key or network. A
consumer can add a provider adapter later without moving safety decisions into
the model.

## Run

```powershell
python -m pytest -q
python demo\run_harness.py
python demo\run_evals.py
```

`demo\run_evals.py` runs the small harness example. A consuming application
can use `EvaluationCaseSpec`, `EvaluationRuntime`, and
`DeterministicEvaluationRunner` for a larger case set.

The repository uses `src` paths for these local commands. In a normal Python
environment, you can also install it with `python -m pip install -e ".[dev]"`.

## Request flow

```text
trusted principal
      |
      v
session ownership -> context compilation -> turn interpretation
      |
      v
skill registry -> plan validation -> permission broker
      |
      v
bounded tool loop -> context compilation -> draft response
      |
      v
citation verification -> safety rules -> recovery -> response and audit
```

The provider never sets the principal or grants a tool. The permission broker
checks each call before the tool runs. The tool must return only permitted
evidence for the trusted principal.

## Response states

| State | Use |
| --- | --- |
| `grounded` | Evidence and citations meet the confidence threshold. |
| `partial` | Evidence exists, but conflict, injection, or moderate confidence limits the answer. |
| `needs_clarification` | The request has no usable evidence or needs more context. |
| `refused` | The request is restricted or attempts to override policy. |
| `escalated` | A human must review a conflict, high-risk request, injection, or low-confidence result. |

## Consumer contract

A consumer supplies:

1. `PrincipalContext` from its own trusted identity service.
2. `SkillDefinition` records with required output sections.
3. `ToolDefinition` records with typed arguments and application-owned handlers.
4. An optional `PermissionBroker` for application-specific tool policy.
5. A provider that implements interpretation, planning, and composition with
   the compiled context contract.

The tool result must identify citations, confidence, conflicts, restrictions,
and instruction-like source content. The context compiler labels tool text as
untrusted data. The provider cannot turn that data into policy.

## Design limits

This is a portfolio harness. The default session store is in memory. It stores
turn summaries, topic identifiers, and citation identifiers. It does not store
retrieved evidence text in memory or in the structured audit sink. A production
consumer must add durable session storage, retention rules, encryption,
concurrency control, and an operational audit store.

## Research basis

The design uses current evaluation guidance:

- [Microsoft Agent Framework evaluation](https://learn.microsoft.com/en-us/agent-framework/agents/evaluation)
  uses provider-neutral evaluators, expected tool calls, and case-level
  results.
- [Microsoft evaluation frameworks](https://learn.microsoft.com/en-us/agents/architecture/evaluation-frameworks)
  separates agent, model, orchestration, and tool evaluation.
- [Google agents-cli evaluation](https://google.github.io/agents-cli/guide/evaluation/)
  separates trace generation, grading, dataset splits, and comparison runs.
- [OpenAI Evals API](https://platform.openai.com/docs/api-reference/evals)
  provides versioned evaluation and grader-oriented result records.

- [Promptfoo multi-turn conversations](https://www.promptfoo.dev/docs/configuration/chat/)
  shows full conversation replay and session-aware tests.
- [Promptfoo assertions](https://www.promptfoo.dev/docs/configuration/expected-outputs/)
  shows deterministic output, trajectory, and context checks.
- [DeepEval multi-turn evaluation](https://deepeval.com/guides/guides-multi-turn-evaluation)
  treats the conversation as the evaluation unit and also checks each turn.
- [Langfuse dataset experiments](https://langfuse.com/guides/cookbook/example_evaluating_multi_turn_conversations)
  shows repeatable dataset runs for conversation regressions.
- [Google ADK sessions and state](https://adk.dev/sessions/session/) and
  [state design](https://adk.dev/sessions/state/) separate session history,
  state, and memory.
- [OWASP LLM01:2025](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)
  distinguishes direct and indirect prompt injection and recommends least
  privilege, content separation, and human approval for high-risk actions.

The project builds a small Python harness instead of adopting a complete
evaluation platform. This keeps the default path offline, deterministic, and
easy to inspect. Promptfoo, DeepEval, and Langfuse remain useful optional tools
for later live-model or red-team runs.
