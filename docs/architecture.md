# Harness architecture

## Boundaries

| Boundary | Owner | Rule |
| --- | --- | --- |
| Identity | Consumer | The consumer supplies the trusted principal. |
| Session | Harness | Bind a session to one principal and tenant. |
| Context | Harness | Compile a bounded context. Label policy, identity, state, memory, user input, and tool data. |
| Intent | Provider plus harness | The provider proposes intent. The harness exposes only configured skills. |
| Planning | Provider plus harness | The provider proposes read calls. The harness validates names and limits. |
| Permission | Harness plus consumer | The broker authorizes each call before the handler runs. |
| Tool | Consumer | The handler performs source-level permission checks and returns typed results. |
| Loop | Harness | Execute each bounded plan step once. Stop at the first denied call. |
| Grounding | Harness | Every final citation must come from a returned tool citation. |
| Safety | Harness | Rules decide refusal, uncertainty, and escalation. |
| Response | Harness | The response has a fixed state and skill section contract. |
| Recovery | Harness | Convert a response state into an explicit next action. |
| Audit | Harness | Store IDs, states, flags, and metrics. Do not accept raw prompt or evidence fields. |

## Source modules

```text
src/assistant_harness/
├── context.py       # context compilation and trust labels
├── memory.py        # bounded session memory
├── skills.py        # skill registry
├── tools.py         # typed read-tool registry
├── permission.py    # pre-invocation permission broker
├── loops.py         # bounded tool loop
├── verification.py  # citation and section checks
├── rules.py         # injection and safety rules
├── recovery.py      # response recovery action
├── audit.py         # structured audit events
├── state.py         # session ownership and storage
└── harness.py       # turn coordinator
```

`harness.py` coordinates these modules. It does not contain the policy for
each boundary.

## State and memory

Session state keeps the active skill, the last standalone question, citation
IDs, gaps, conflicts, and a small topic memory. `memory.py` selects and writes
that memory. It does not grant access or store retrieved evidence text.

The harness stores the current user message in the in-memory turn history so a
consumer can replay a session in the same process. A durable consumer must
define retention and redaction rules before persistence.

A follow-up uses the previous standalone question as context. `context.py`
compiles the new turn. `loops.py` re-runs the permissioned tool. The harness
does not trust old citations as current authorization.

## Context compilation

`context.py` creates blocks for application policy, principal identity, session
state, configured skill, user input, memory, and tool results. It labels each
block as trusted or untrusted and applies `max_context_characters`.

The compiler always keeps policy, principal, and user blocks. It drops lower
priority blocks when the budget is full. Tool results remain untrusted even
when they contain useful citations.

## Safety rules

The order is deterministic:

1. Direct prompt injection is refused before tool execution.
2. A restricted tool result is refused without returning its citation.
3. Citation validation failure cannot produce a grounded response.
4. No evidence produces a clarification response.
5. High-risk conflicts, indirect injection, and low confidence escalate.
6. Lower-risk conflicts and indirect injection produce a partial response.
7. Moderate confidence produces a partial response.
8. High confidence with valid citations produces a grounded response.

The grounding verifier records whether required sections exist, whether every
citation belongs to a tool result, and how many required sections have citation
coverage. The confidence gate then decides the final response state.

Source text is data. It cannot add tools, change the principal, change
permissions, or create actions.

## Permission and tool contract

Tools have a name, description, typed argument model, handler, and read-only
flag. `permission.py` checks the skill allowlist and read-only flag before
`tools.py` validates arguments and invokes the handler. The handler can apply
source-specific document permissions.

Phase 4 accepts read-only tools only. A future action system must use a
separate proposal, confirmation, policy, and execution boundary.

## Recovery and audit

`recovery.py` maps each final state to `none`, `return_partial`,
`ask_for_context`, `refuse`, or `escalate`. It does not retry hidden work.

`audit.py` records event type, principal, tenant, session, turn, tool names,
citation IDs, safety flags, and response state. It rejects metadata keys that
look like raw message or evidence text.
