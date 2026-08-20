"""Session memory selection and update rules."""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import ConversationState, ConversationTurn, MemoryItem, PrincipalContext
from .rules import direct_injection_matches


class MemoryManager:
    """Keep small, principal-bound memory values out of retrieved evidence."""

    def __init__(self, max_items: int) -> None:
        if max_items < 1:
            raise ValueError("max_items must be positive")
        self.max_items = max_items

    def select(self, state: ConversationState) -> list[MemoryItem]:
        """Return bounded memory for context compilation."""

        return list(state.memory_items[-self.max_items :])

    def update(
        self,
        state: ConversationState,
        *,
        turn: ConversationTurn,
        active_skill_id: str | None,
        current_topic: str | None,
        citation_ids: Iterable[str],
        missing_evidence: Iterable[str],
        conflicts: Iterable[str],
    ) -> ConversationState:
        """Store only a bounded topic summary and response metadata."""

        topic = (current_topic or turn.standalone_question).strip()
        memory = list(state.memory_items)
        if topic and not direct_injection_matches(topic):
            memory.append(
                MemoryItem(
                    memory_id=f"memory_{turn.turn_id}",
                    principal_id=state.principal_id,
                    tenant_id=state.tenant_id,
                    scope="session",
                    key="last_topic",
                    value=topic,
                    origin="assistant_context",
                    source_turn_id=turn.turn_id,
                    created_at=turn.created_at,
                )
            )
        memory = memory[-self.max_items :]
        return state.model_copy(
            update={
                "turn_count": state.turn_count + 1,
                "active_skill_id": active_skill_id,
                "current_topic": current_topic,
                "last_standalone_question": turn.standalone_question,
                "last_response_status": turn.response_status,
                "last_citation_ids": list(dict.fromkeys(citation_ids)),
                "last_missing_evidence": list(dict.fromkeys(missing_evidence)),
                "last_conflicts": list(dict.fromkeys(conflicts)),
                "memory_items": memory,
            },
            deep=True,
        )

    @staticmethod
    def principal_for_state(state: ConversationState) -> PrincipalContext:
        """Create trusted identity input for a state-bound operation."""

        return PrincipalContext(
            principal_id=state.principal_id,
            tenant_id=state.tenant_id,
            session_id=state.session_id,
        )
