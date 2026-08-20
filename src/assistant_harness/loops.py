"""Bounded tool execution loop."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

from .contracts import (
    AssistantPlan,
    IntentDecision,
    PermissionDecision,
    PrincipalContext,
    SkillDefinition,
    ToolCallRecord,
    ToolResult,
)
from .permission import PermissionBroker
from .tools import ToolInvocationError, ToolRegistry


@dataclass(frozen=True)
class LoopExecution:
    """Result of one bounded plan execution."""

    tool_results: list[ToolResult]
    tool_calls: list[ToolCallRecord]
    permission_denied: PermissionDecision | None = None


class AssistantTurnLoop:
    """Execute validated plan steps with permission checks and tool limits."""

    def __init__(
        self,
        *,
        tools: ToolRegistry,
        permission_broker: PermissionBroker,
        id_factory: Callable[[str], str],
    ) -> None:
        self.tools = tools
        self.permission_broker = permission_broker
        self._id = id_factory

    def execute(
        self,
        *,
        principal: PrincipalContext,
        skill: SkillDefinition,
        interpretation: IntentDecision,
        plan: AssistantPlan,
    ) -> LoopExecution:
        """Run each plan step once and stop at the first denied call."""

        tool_results: list[ToolResult] = []
        tool_calls: list[ToolCallRecord] = []
        for step in plan.steps:
            tool = self.tools.get(step.tool_name)
            permission = self.permission_broker.authorize(
                principal=principal,
                skill=skill,
                tool=tool,
                arguments=step.arguments,
            )
            if not permission.allowed:
                result = ToolResult(
                    tool_name=step.tool_name,
                    query=str(step.arguments.get("query", interpretation.standalone_question)),
                    restricted=True,
                    no_evidence=True,
                    notes=[permission.reason_code],
                )
                call = ToolCallRecord(
                    call_id=self._id("call"),
                    tool_name=step.tool_name,
                    arguments=step.arguments,
                    result_status="permission_denied",
                    citation_ids=[],
                    latency_ms=0.0,
                )
                tool_results.append(result)
                tool_calls.append(call)
                return LoopExecution(tool_results, tool_calls, permission)

            started = time.perf_counter()
            try:
                result = tool.invoke(principal, step.arguments)
                result_status = _result_status(result)
            except ToolInvocationError as exc:
                result = ToolResult(
                    tool_name=step.tool_name,
                    query=str(step.arguments.get("query", interpretation.standalone_question)),
                    no_evidence=True,
                    notes=["tool invocation failed", str(exc)],
                )
                result_status = "failed"
            tool_results.append(result)
            call = ToolCallRecord(
                call_id=self._id("call"),
                tool_name=step.tool_name,
                arguments=step.arguments,
                result_status=result_status,
                citation_ids=[citation.citation_id for citation in result.citations],
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
            tool_calls.append(call)
        return LoopExecution(tool_results, tool_calls)


def _result_status(result: ToolResult) -> str:
    if result.restricted:
        return "restricted"
    if result.no_evidence:
        return "empty"
    return "matched"
