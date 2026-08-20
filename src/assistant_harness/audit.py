"""Structured audit event creation and storage."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from datetime import datetime
from threading import RLock
from typing import Protocol

from .contracts import AuditEvent, PrincipalContext, ResponseStatus, SafetyFlag


class AuditSink(Protocol):
    """Storage boundary for structured audit events."""

    def append(self, event: AuditEvent) -> None:
        """Persist one event."""


class ListAuditSink:
    """In-memory audit sink for deterministic evidence and tests."""

    def __init__(self) -> None:
        self.events: list[AuditEvent] = []
        self._lock = RLock()

    def append(self, event: AuditEvent) -> None:
        with self._lock:
            self.events.append(deepcopy(event))

    def by_session(self, session_id: str) -> list[AuditEvent]:
        with self._lock:
            return [deepcopy(event) for event in self.events if event.session_id == session_id]


class AuditLogger:
    """Create audit records without accepting raw prompt or evidence fields."""

    def __init__(
        self,
        *,
        sink: AuditSink,
        id_factory: Callable[[str], str],
        clock: Callable[[], datetime],
    ) -> None:
        self.sink = sink
        self._id = id_factory
        self._clock = clock

    def record(
        self,
        *,
        event_type: str,
        principal: PrincipalContext,
        turn_id: str,
        response_status: ResponseStatus | None = None,
        safety_flags: list[SafetyFlag] | tuple[SafetyFlag, ...] | None = None,
        tool_names: list[str] | None = None,
        citation_ids: list[str] | None = None,
        metadata: dict[str, str] | None = None,
    ) -> None:
        """Write one identity-, action-, and outcome-bound event."""

        safe_metadata = {
            key: value[:200]
            for key, value in (metadata or {}).items()
            if key and value and "message" not in key.lower() and "text" not in key.lower()
        }
        self.sink.append(
            AuditEvent(
                event_id=self._id("audit"),
                event_type=event_type,
                occurred_at=self._clock(),
                principal_id=principal.principal_id,
                tenant_id=principal.tenant_id,
                session_id=principal.session_id,
                turn_id=turn_id,
                response_status=response_status,
                safety_flags=list(safety_flags or []),
                tool_names=tool_names or [],
                citation_ids=citation_ids or [],
                metadata=safe_metadata,
            )
        )
