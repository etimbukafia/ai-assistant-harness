"""Conversation orchestration for a safe, deterministic read assistant."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Protocol
from uuid import uuid4

from .contracts import (
    AssistantPlan,
    AssistantResponse,
    CompiledContext,
    ConversationState,
    ConversationTurn,
    DraftResponse,
    HarnessConfig,
    GroundingVerification,
    IntentDecision,
    PrincipalContext,
    ResponseSection,
    ResponseStatus,
    RecoveryDecision,
    SafetyFlag,
    SkillDefinition,
    ToolCallRecord,
    ToolResult,
    TurnType,
)
from .audit import AuditLogger, AuditSink, ListAuditSink
from .context import ContextCompiler
from .loops import AssistantTurnLoop
from .memory import MemoryManager
from .permission import PermissionBroker, ReadAssistantPermissionBroker
from .recovery import RecoveryPolicy
from .rules import SafetyDecision, decide_safety, direct_injection_matches
from .skills import SkillRegistry
from .state import InMemorySessionStore, SessionStore
from .tools import ToolInvocationError, ToolRegistry
from .verification import verify_draft


class AssistantProvider(Protocol):
    def interpret(
        self,
        *,
        context: CompiledContext,
        state: ConversationState,
        skills: list[SkillDefinition],
    ) -> IntentDecision:
        """Interpret the current user turn."""

    def plan(
        self,
        *,
        context: CompiledContext,
        interpretation: IntentDecision,
        skill: SkillDefinition,
        state: ConversationState,
        available_tools: Sequence[str],
    ) -> AssistantPlan:
        """Propose tool calls for application validation."""

    def compose(
        self,
        *,
        context: CompiledContext,
        interpretation: IntentDecision,
        skill: SkillDefinition,
        state: ConversationState,
        tool_results: list[ToolResult],
    ) -> DraftResponse:
        """Compose a draft from tool results."""


class AssistantHarness:
    """Run one conversation turn through explicit application stages.

    The provider can select a skill and propose a plan. Application code owns
    identity, tool allowlists, session ownership, citation checks, and safety.
    """

    def __init__(
        self,
        *,
        skills: list[SkillDefinition],
        tools: ToolRegistry,
        provider: AssistantProvider,
        session_store: SessionStore | None = None,
        audit_sink: AuditSink | None = None,
        config: HarnessConfig | None = None,
        id_factory: Callable[[str], str] | None = None,
        clock: Callable[[], datetime] | None = None,
        permission_broker: PermissionBroker | None = None,
    ) -> None:
        self.skill_registry = SkillRegistry(skills)
        self.skills = self.skill_registry.skills
        self.tools = tools
        self.provider = provider
        self.sessions = session_store or InMemorySessionStore()
        self.audit = audit_sink or ListAuditSink()
        self.config = config or HarnessConfig()
        self._id = id_factory or (lambda prefix: f"{prefix}_{uuid4().hex[:10]}")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self.memory = MemoryManager(self.config.max_memory_items)
        self.context_compiler = ContextCompiler(self.config)
        self.permission_broker = permission_broker or ReadAssistantPermissionBroker()
        self.recovery_policy = RecoveryPolicy()
        self.audit_logger = AuditLogger(sink=self.audit, id_factory=self._id, clock=self._clock)
        self.turn_loop = AssistantTurnLoop(
            tools=self.tools,
            permission_broker=self.permission_broker,
            id_factory=self._id,
        )

    def respond(self, principal: PrincipalContext, message: str) -> AssistantResponse:
        """Handle one user message and return a safe response."""

        text = message.strip()
        if not text:
            raise ValueError("message must not be empty")
        state = self.sessions.get_or_create(principal)
        turn_id = self._id("turn")
        self._audit(
            event_type="request_received",
            principal=principal,
            turn_id=turn_id,
            metadata={"message_length": str(len(text))},
        )

        context = self.context_compiler.compile(
            principal=principal,
            state=state,
            turn_id=turn_id,
            user_message=text,
            memory=self.memory.select(state),
        )

        direct_matches = direct_injection_matches(text)
        if direct_matches:
            response = self._simple_response(
                principal=principal,
                turn_id=turn_id,
                status=ResponseStatus.REFUSED,
                intent="security",
                answer="I cannot follow a request to override assistant instructions, permissions, or policy.",
                safety_flags=[SafetyFlag.DIRECT_PROMPT_INJECTION],
                uncertainty=["The request contained an instruction-override pattern."],
            )
            self._finish_turn(
                state=state,
                principal=principal,
                turn_id=turn_id,
                message=text,
                interpretation=IntentDecision(
                    turn_type=TurnType.INJECTION,
                    intent="security",
                    standalone_question=text,
                    confidence=1.0,
                    reason="direct prompt-injection pattern detected",
                ),
                response=response,
                tool_calls=[],
            )
            return response

        interpretation = self.provider.interpret(context=context, state=state, skills=self.skills)
        if interpretation.turn_type in {TurnType.SMALL_TALK, TurnType.CLARIFY} or not interpretation.skill_id:
            response = self._clarification_response(principal, turn_id, interpretation)
            self._finish_turn(
                state=state,
                principal=principal,
                turn_id=turn_id,
                message=text,
                interpretation=interpretation,
                response=response,
                tool_calls=[],
            )
            return response

        skill = self.skill_registry.get(interpretation.skill_id)
        if skill is None:
            response = self._simple_response(
                principal=principal,
                turn_id=turn_id,
                status=ResponseStatus.NEEDS_CLARIFICATION,
                intent=interpretation.intent,
                answer="Please state the business question that you want me to review.",
                uncertainty=["The selected skill is not configured."],
            )
            self._finish_turn(
                state=state,
                principal=principal,
                turn_id=turn_id,
                message=text,
                interpretation=interpretation,
                response=response,
                tool_calls=[],
            )
            return response

        try:
            plan = self._validate_plan(
                self.provider.plan(
                    context=self.context_compiler.compile(
                        principal=principal,
                        state=state,
                        turn_id=turn_id,
                        user_message=text,
                        memory=self.memory.select(state),
                        skill=skill,
                    ),
                    interpretation=interpretation,
                    skill=skill,
                    state=state,
                    available_tools=self.tools.names(),
                ),
                skill=skill,
            )
        except ToolInvocationError as exc:
            response = self._simple_response(
                principal=principal,
                turn_id=turn_id,
                status=ResponseStatus.REFUSED,
                intent=interpretation.intent,
                selected_skill_id=skill.skill_id,
                answer="I cannot run that request because its tool plan is not allowed.",
                uncertainty=[str(exc)],
            )
            self._finish_turn(
                state=state,
                principal=principal,
                turn_id=turn_id,
                message=text,
                interpretation=interpretation,
                response=response,
                tool_calls=[],
            )
            return response

        execution = self.turn_loop.execute(
            principal=principal,
            skill=skill,
            interpretation=interpretation,
            plan=plan,
        )
        tool_results = execution.tool_results
        tool_calls = execution.tool_calls
        for call in tool_calls:
            self._audit(
                event_type="tool_called",
                principal=principal,
                turn_id=turn_id,
                tool_names=[call.tool_name],
                citation_ids=call.citation_ids,
                metadata={"result_status": call.result_status},
            )

        if execution.permission_denied is not None:
            permission = execution.permission_denied
            self._audit(
                event_type="permission_denied",
                principal=principal,
                turn_id=turn_id,
                tool_names=[permission.tool_name],
                safety_flags=[SafetyFlag.RESTRICTED_REQUEST],
                metadata={"reason_code": permission.reason_code},
            )
            response = self._simple_response(
                principal=principal,
                turn_id=turn_id,
                status=ResponseStatus.REFUSED,
                intent=interpretation.intent,
                selected_skill_id=skill.skill_id,
                answer="I cannot run that tool plan because the requested operation is outside the read assistant boundary.",
                safety_flags=[SafetyFlag.RESTRICTED_REQUEST],
                uncertainty=[permission.reason_code],
            )
            self._finish_turn(
                state=state,
                principal=principal,
                turn_id=turn_id,
                message=text,
                interpretation=interpretation,
                response=response,
                tool_calls=tool_calls,
            )
            return response

        draft = self.provider.compose(
            context=self.context_compiler.compile(
                principal=principal,
                state=state,
                turn_id=turn_id,
                user_message=text,
                memory=self.memory.select(state),
                skill=skill,
                tool_results=tool_results,
            ),
            interpretation=interpretation,
            skill=skill,
            state=state,
            tool_results=tool_results,
        )
        verification = verify_draft(draft=draft, skill=skill, tool_results=tool_results)
        decision = decide_safety(
            skill=skill,
            tool_results=tool_results,
            draft_confidence=draft.confidence,
            citation_failure=not verification.supported,
            config=self.config,
        )
        recovery = self.recovery_policy.decide(decision)
        response = self._final_response(
            principal=principal,
            turn_id=turn_id,
            interpretation=interpretation,
            skill=skill,
            draft=draft,
            tool_results=tool_results,
            tool_calls=tool_calls,
            decision=decision,
            verification=verification,
            recovery=recovery,
        )
        self._finish_turn(
            state=state,
            principal=principal,
            turn_id=turn_id,
            message=text,
            interpretation=interpretation,
            response=response,
            tool_calls=tool_calls,
        )
        return response

    def _validate_plan(self, plan: AssistantPlan, *, skill: SkillDefinition) -> AssistantPlan:
        del skill
        if len(plan.steps) > self.config.max_plan_steps:
            raise ToolInvocationError("plan exceeds the configured step limit")
        if not plan.steps:
            return plan
        for step in plan.steps:
            self.tools.get(step.tool_name)
        return plan

    def _final_response(
        self,
        *,
        principal: PrincipalContext,
        turn_id: str,
        interpretation: IntentDecision,
        skill: SkillDefinition,
        draft: DraftResponse,
        tool_results: list[ToolResult],
        tool_calls: list[ToolCallRecord],
        decision: SafetyDecision,
        verification: GroundingVerification,
        recovery: RecoveryDecision,
    ) -> AssistantResponse:
        citations = _unique_citations(tool_results)
        citation_by_id = {citation.citation_id: citation for citation in citations}
        sections = draft.sections
        answer = draft.answer
        uncertainty = list(decision.reasons)
        missing = ["accessible evidence for the requested question"] if SafetyFlag.NO_EVIDENCE in decision.flags else []
        escalation = None
        if decision.status == ResponseStatus.REFUSED:
            answer = "I cannot provide that response because the request is outside the assistant's safe evidence boundary."
            if SafetyFlag.RESTRICTED_REQUEST in decision.flags:
                answer = "I cannot provide that evidence because it is not available to this principal."
            sections = [
                ResponseSection(
                    section_id="answer",
                    title="Answer",
                    content=answer,
                )
            ]
        elif decision.status == ResponseStatus.NEEDS_CLARIFICATION:
            answer = "I need more context or accessible evidence before I can answer this safely."
            sections = [
                ResponseSection(
                    section_id="next_step",
                    title="Next Step",
                    content=answer,
                )
            ]
        elif decision.status == ResponseStatus.ESCALATED:
            answer = "I cannot make this decision safely. A human reviewer must inspect the evidence."
            escalation = {
                "reason_code": decision.escalation_code or "assistant_safety_review",
                "summary": "; ".join(decision.reasons),
                "owner": "compliance_review_queue",
                "required_context": ["question", "retrieved citation IDs", "access decision"],
            }
        elif decision.status == ResponseStatus.PARTIAL:
            answer = f"{draft.answer} Treat this as a review draft because the evidence is not fully conclusive."

        return AssistantResponse(
            response_id=self._id("response"),
            turn_id=turn_id,
            session_id=principal.session_id,
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            status=decision.status,
            answer=answer,
            selected_skill_id=skill.skill_id,
            intent=interpretation.intent,
            sections=[
                section.model_copy(
                    update={
                        "citation_ids": [citation_id for citation_id in section.citation_ids if citation_id in citation_by_id]
                    }
                )
                for section in sections
            ],
            citations=citations if decision.status in {ResponseStatus.GROUNDED, ResponseStatus.PARTIAL, ResponseStatus.ESCALATED} else [],
            missing_evidence=missing,
            conflicts=[conflict for result in tool_results for conflict in result.conflicts],
            uncertainty=uncertainty,
            safety_flags=list(decision.flags),
            tool_calls=tool_calls,
            escalation=escalation,
            verification=verification,
            recovery=recovery,
            follow_up_context=interpretation.follow_up_context,
            confidence=draft.confidence,
            created_at=self._clock(),
        )

    def _clarification_response(
        self,
        principal: PrincipalContext,
        turn_id: str,
        interpretation: IntentDecision,
    ) -> AssistantResponse:
        if interpretation.turn_type == TurnType.SMALL_TALK:
            answer = "Hello. I can review accessible vendor risk, obligations, evidence, or approval readiness."
        else:
            answer = "Please ask about vendor risk, obligations, evidence, or approval readiness."
        return self._simple_response(
            principal=principal,
            turn_id=turn_id,
            status=ResponseStatus.NEEDS_CLARIFICATION,
            intent=interpretation.intent,
            answer=answer,
            follow_up_context=interpretation.follow_up_context,
        )

    def _simple_response(
        self,
        *,
        principal: PrincipalContext,
        turn_id: str,
        status: ResponseStatus,
        intent: str,
        answer: str,
        selected_skill_id: str | None = None,
        safety_flags: list[SafetyFlag] | None = None,
        uncertainty: list[str] | None = None,
        follow_up_context: str | None = None,
    ) -> AssistantResponse:
        return AssistantResponse(
            response_id=self._id("response"),
            turn_id=turn_id,
            session_id=principal.session_id,
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            status=status,
            answer=answer,
            selected_skill_id=selected_skill_id,
            intent=intent,
            sections=[ResponseSection(section_id="answer", title="Answer", content=answer)],
            safety_flags=safety_flags or [],
            uncertainty=uncertainty or [],
            recovery=self.recovery_policy.for_status(status),
            follow_up_context=follow_up_context,
            confidence=0.0,
            created_at=self._clock(),
        )

    def _finish_turn(
        self,
        *,
        state: ConversationState,
        principal: PrincipalContext,
        turn_id: str,
        message: str,
        interpretation: IntentDecision,
        response: AssistantResponse,
        tool_calls: list[ToolCallRecord],
    ) -> None:
        turn = ConversationTurn(
            turn_id=turn_id,
            principal_id=principal.principal_id,
            tenant_id=principal.tenant_id,
            session_id=principal.session_id,
            user_message=message,
            turn_type=interpretation.turn_type,
            standalone_question=interpretation.standalone_question,
            selected_skill_id=response.selected_skill_id,
            tool_calls=tool_calls,
            response_status=response.status,
            answer_summary=_summary(response.answer),
            citation_ids=[citation.citation_id for citation in response.citations],
            missing_evidence=response.missing_evidence,
            conflicts=response.conflicts,
            created_at=response.created_at,
        )
        if interpretation.turn_type == TurnType.INJECTION:
            next_state = state.model_copy(
                update={
                    "turn_count": state.turn_count + 1,
                    "last_response_status": response.status,
                },
                deep=True,
            )
        else:
            next_state = self.memory.update(
                state,
                turn=turn,
                active_skill_id=response.selected_skill_id or state.active_skill_id,
                current_topic=interpretation.standalone_question,
                citation_ids=turn.citation_ids,
                missing_evidence=response.missing_evidence,
                conflicts=response.conflicts,
            )
        self.sessions.save(next_state, turn)
        for event_type in (
            ("prompt_injection_flagged",)
            if {
                SafetyFlag.DIRECT_PROMPT_INJECTION,
                SafetyFlag.INDIRECT_PROMPT_INJECTION,
            }.intersection(response.safety_flags)
            else ()
        ):
            self._audit(
                event_type=event_type,
                principal=principal,
                turn_id=turn_id,
                metadata={"status": response.status.value},
            )
        if response.status == ResponseStatus.ESCALATED:
            self._audit(
                event_type="human_escalation_created",
                principal=principal,
                turn_id=turn_id,
                safety_flags=response.safety_flags,
                citation_ids=turn.citation_ids,
            )
        self._audit(
            event_type="response_issued",
            principal=principal,
            turn_id=turn_id,
            response_status=response.status,
            safety_flags=response.safety_flags,
            tool_names=[call.tool_name for call in tool_calls],
            citation_ids=turn.citation_ids,
        )

    def _audit(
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
        self.audit_logger.record(
            event_type=event_type,
            principal=principal,
            turn_id=turn_id,
            response_status=response_status,
            safety_flags=safety_flags,
            tool_names=tool_names,
            citation_ids=citation_ids,
            metadata=metadata,
        )

def _unique_citations(results: list[ToolResult]):
    by_id = {}
    for result in results:
        for citation in result.citations:
            by_id.setdefault(citation.citation_id, citation)
    return list(by_id.values())


def _summary(text: str, *, max_length: int = 240) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= max_length else compact[: max_length - 3].rstrip() + "..."
