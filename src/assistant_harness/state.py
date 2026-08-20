"""Principal-bound conversation state and session storage."""

from __future__ import annotations

from copy import deepcopy
from threading import RLock
from typing import Protocol

from .contracts import (
    ConversationState,
    ConversationTurn,
    PrincipalContext,
)


class SessionOwnershipError(RuntimeError):
    """Raised when a session is used by a different principal or tenant."""


class SessionStore(Protocol):
    def get_or_create(self, principal: PrincipalContext) -> ConversationState:
        """Return a principal-bound session state."""

    def save(self, state: ConversationState, turn: ConversationTurn) -> None:
        """Save state and an audit-safe turn summary."""

    def history(self, principal: PrincipalContext) -> list[ConversationTurn]:
        """Return summaries for the principal-bound session."""


class InMemorySessionStore:
    """Small deterministic store for local runs and tests.

    The store keeps turn summaries, not citation text or raw tool output.
    """

    def __init__(self) -> None:
        self._states: dict[str, ConversationState] = {}
        self._turns: dict[str, list[ConversationTurn]] = {}
        self._lock = RLock()

    def get_or_create(self, principal: PrincipalContext) -> ConversationState:
        with self._lock:
            state = self._states.get(principal.session_id)
            if state is None:
                state = ConversationState(
                    session_id=principal.session_id,
                    principal_id=principal.principal_id,
                    tenant_id=principal.tenant_id,
                )
                self._states[principal.session_id] = state
                self._turns[principal.session_id] = []
            self._assert_owner(state, principal)
            return deepcopy(state)

    def save(self, state: ConversationState, turn: ConversationTurn) -> None:
        with self._lock:
            if turn.session_id != state.session_id:
                raise SessionOwnershipError("turn and state session IDs do not match")
            if turn.principal_id != state.principal_id or turn.tenant_id != state.tenant_id:
                raise SessionOwnershipError("turn does not belong to the session owner")
            self._states[state.session_id] = deepcopy(state)
            self._turns.setdefault(state.session_id, []).append(deepcopy(turn))

    def history(self, principal: PrincipalContext) -> list[ConversationTurn]:
        with self._lock:
            state = self._states.get(principal.session_id)
            if state is None:
                return []
            self._assert_owner(state, principal)
            return deepcopy(self._turns.get(principal.session_id, []))

    @staticmethod
    def _assert_owner(state: ConversationState, principal: PrincipalContext) -> None:
        if state.principal_id != principal.principal_id or state.tenant_id != principal.tenant_id:
            raise SessionOwnershipError("session belongs to a different principal or tenant")
