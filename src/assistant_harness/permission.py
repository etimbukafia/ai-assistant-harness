"""Permission broker for planned tool calls."""

from __future__ import annotations

from typing import Any
from typing import Protocol

from .contracts import PermissionDecision, PrincipalContext, SkillDefinition
from .tools import ToolDefinition


class PermissionBroker(Protocol):
    """Application boundary that authorizes one tool call."""

    def authorize(
        self,
        *,
        principal: PrincipalContext,
        skill: SkillDefinition,
        tool: ToolDefinition,
        arguments: dict[str, Any],
    ) -> PermissionDecision:
        """Return an allow or deny decision before tool invocation."""


class ReadAssistantPermissionBroker:
    """Default broker for a read-only assistant."""

    def authorize(
        self,
        *,
        principal: PrincipalContext,
        skill: SkillDefinition,
        tool: ToolDefinition,
        arguments: dict[str, Any],
    ) -> PermissionDecision:
        del arguments
        if tool.name not in skill.allowed_tools:
            return PermissionDecision(
                allowed=False,
                principal_id=principal.principal_id,
                tenant_id=principal.tenant_id,
                tool_name=tool.name,
                reason_code="skill_tool_not_allowed",
            )
        if not tool.read_only:
            return PermissionDecision(
                allowed=False,
                principal_id=principal.principal_id,
                tenant_id=principal.tenant_id,
                tool_name=tool.name,
                reason_code="read_only_tool_required",
            )
        return PermissionDecision(
            allowed=True,
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            tool_name=tool.name,
            reason_code="allowed_by_read_assistant_policy",
        )
