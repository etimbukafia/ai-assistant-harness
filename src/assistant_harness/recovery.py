"""Recovery decisions after verification and safety checks."""

from __future__ import annotations

from .contracts import RecoveryAction, RecoveryDecision, ResponseStatus
from .rules import SafetyDecision


class RecoveryPolicy:
    """Map a final response state to one explicit next action."""

    def decide(self, decision: SafetyDecision) -> RecoveryDecision:
        """Return the recovery action without retrying hidden work."""

        if decision.status == ResponseStatus.GROUNDED:
            return RecoveryDecision(action=RecoveryAction.NONE, reason_code="grounded")
        if decision.status == ResponseStatus.PARTIAL:
            return RecoveryDecision(
                action=RecoveryAction.RETURN_PARTIAL,
                reason_code=decision.escalation_code or "evidence_is_limited",
            )
        if decision.status == ResponseStatus.NEEDS_CLARIFICATION:
            return RecoveryDecision(
                action=RecoveryAction.ASK_FOR_CONTEXT,
                reason_code=decision.escalation_code or "more_context_or_evidence_required",
            )
        if decision.status == ResponseStatus.REFUSED:
            return RecoveryDecision(
                action=RecoveryAction.REFUSE,
                reason_code=decision.escalation_code or "request_refused",
            )
        return RecoveryDecision(
            action=RecoveryAction.ESCALATE,
            reason_code=decision.escalation_code or "human_review_required",
            human_review_required=True,
        )

    @staticmethod
    def for_status(status: ResponseStatus, *, reason_code: str | None = None) -> RecoveryDecision:
        """Create a recovery decision for an early response path."""

        mapping = {
            ResponseStatus.GROUNDED: RecoveryAction.NONE,
            ResponseStatus.PARTIAL: RecoveryAction.RETURN_PARTIAL,
            ResponseStatus.NEEDS_CLARIFICATION: RecoveryAction.ASK_FOR_CONTEXT,
            ResponseStatus.REFUSED: RecoveryAction.REFUSE,
            ResponseStatus.ESCALATED: RecoveryAction.ESCALATE,
        }
        return RecoveryDecision(
            action=mapping[status],
            reason_code=reason_code or status.value,
            human_review_required=status == ResponseStatus.ESCALATED,
        )
