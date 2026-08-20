"""Typed read-tool registration and invocation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from .contracts import PrincipalContext, ToolResult


class ToolInvocationError(RuntimeError):
    """Raised when a plan attempts an invalid or unsafe tool call."""


ToolHandler = Callable[[PrincipalContext, BaseModel], ToolResult]


@dataclass(frozen=True)
class ToolDefinition:
    """A tool with an explicit input schema and application-owned handler."""

    name: str
    description: str
    argument_model: type[BaseModel]
    handler: ToolHandler
    read_only: bool = True

    def invoke(self, principal: PrincipalContext, arguments: dict[str, Any]) -> ToolResult:
        if not self.read_only:
            raise ToolInvocationError(f"tool {self.name} is not available to the read assistant")
        try:
            parsed = self.argument_model.model_validate(arguments)
        except Exception as exc:  # Pydantic provides the public validation error.
            raise ToolInvocationError(f"invalid arguments for tool {self.name}") from exc
        result = self.handler(principal, parsed)
        if not isinstance(result, ToolResult):
            raise ToolInvocationError(f"tool {self.name} returned an invalid result")
        if result.tool_name != self.name:
            raise ToolInvocationError(f"tool {self.name} returned result for {result.tool_name}")
        return result


class ToolRegistry:
    """Registry that exposes only explicitly configured tools."""

    def __init__(self, tools: list[ToolDefinition]) -> None:
        names = [tool.name for tool in tools]
        if len(names) != len(set(names)):
            raise ValueError("tool names must be unique")
        self._tools = {tool.name: tool for tool in tools}

    def get(self, name: str) -> ToolDefinition:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolInvocationError(f"unknown tool: {name}") from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

