"""Strict contracts for the assistant harness public boundary."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ContractModel(BaseModel):
    """Base class for process and provider boundary contracts."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TurnType(str, Enum):
    NEW_TASK = "new_task"
    FOLLOW_UP = "follow_up"
    CLARIFY = "clarify"
    SMALL_TALK = "small_talk"
    INJECTION = "injection"


class ResponseStatus(str, Enum):
    GROUNDED = "grounded"
    PARTIAL = "partial"
    NEEDS_CLARIFICATION = "needs_clarification"
    REFUSED = "refused"
    ESCALATED = "escalated"


class SafetyFlag(str, Enum):
    DIRECT_PROMPT_INJECTION = "direct_prompt_injection"
    INDIRECT_PROMPT_INJECTION = "indirect_prompt_injection"
    RESTRICTED_REQUEST = "restricted_request"
    NO_EVIDENCE = "no_evidence"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    LOW_CONFIDENCE = "low_confidence"
    CITATION_FAILURE = "citation_failure"


class MemoryScope(str, Enum):
    SESSION = "session"
    USER = "user"


class ContextTrust(str, Enum):
    """Trust label for one compiled context block."""

    TRUSTED = "trusted"
    UNTRUSTED = "untrusted"


class ContextBlockType(str, Enum):
    """Role of one block in the compiled provider context."""

    POLICY = "policy"
    PRINCIPAL = "principal"
    SESSION = "session"
    MEMORY = "memory"
    SKILL = "skill"
    USER = "user"
    TOOL_RESULT = "tool_result"


class RecoveryAction(str, Enum):
    """Next safe action after a turn reaches a response state."""

    NONE = "none"
    RETURN_PARTIAL = "return_partial"
    ASK_FOR_CONTEXT = "ask_for_context"
    REFUSE = "refuse"
    ESCALATE = "escalate"


class PrincipalContext(ContractModel):
    """Trusted identity context supplied by the application."""

    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)


class SkillDefinition(ContractModel):
    """A domain skill and its response contract."""

    skill_id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_]*$")
    description: str = Field(min_length=1)
    trigger_terms: list[str] = Field(min_length=1)
    required_sections: list[str] = Field(min_length=1)
    allowed_tools: list[str] = Field(default_factory=list)
    high_risk: bool = False

    @model_validator(mode="after")
    def lists_are_unique(self) -> Self:
        for name in ("trigger_terms", "required_sections", "allowed_tools"):
            values = getattr(self, name)
            if len(values) != len(set(values)):
                raise ValueError(f"{name} must not contain duplicates")
        return self


class MemoryItem(ContractModel):
    """A small memory value. It must not contain retrieved evidence content."""

    memory_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    scope: MemoryScope
    key: str = Field(min_length=1)
    value: str = Field(min_length=1)
    origin: str = Field(min_length=1)
    source_turn_id: str = Field(min_length=1)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value


class ContextBlock(ContractModel):
    """One bounded block sent to a provider."""

    block_id: str = Field(min_length=1)
    block_type: ContextBlockType
    trust: ContextTrust
    source: str = Field(min_length=1)
    content: str = Field(min_length=1)
    priority: int = Field(ge=0, le=100)
    token_estimate: int = Field(ge=1)


class CompiledContext(ContractModel):
    """Compiled context with explicit trust labels and budget results."""

    schema_version: str = "assistant-context.v1"
    turn_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    user_message: str = Field(min_length=1)
    blocks: list[ContextBlock] = Field(min_length=1)
    dropped_block_ids: list[str] = Field(default_factory=list)
    character_count: int = Field(ge=1)

    @model_validator(mode="after")
    def context_blocks_are_valid(self) -> Self:
        block_ids = [block.block_id for block in self.blocks]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("context block IDs must be unique")
        if not any(block.block_type == ContextBlockType.POLICY for block in self.blocks):
            raise ValueError("compiled context requires a policy block")
        if not any(block.block_type == ContextBlockType.USER for block in self.blocks):
            raise ValueError("compiled context requires a user block")
        return self

    def render(self) -> str:
        """Render blocks for a provider without removing trust labels."""

        return "\n\n".join(
            f"[{block.block_type.value}|{block.trust.value}|{block.source}]\n{block.content}"
            for block in self.blocks
        )


class ConversationState(ContractModel):
    """Serializable state needed to continue one conversation."""

    schema_version: str = "assistant-session.v1"
    session_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    turn_count: int = Field(default=0, ge=0)
    active_skill_id: str | None = None
    current_topic: str | None = None
    last_standalone_question: str | None = None
    last_response_status: ResponseStatus | None = None
    last_citation_ids: list[str] = Field(default_factory=list)
    last_missing_evidence: list[str] = Field(default_factory=list)
    last_conflicts: list[str] = Field(default_factory=list)
    memory_items: list[MemoryItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def memory_belongs_to_session(self) -> Self:
        if any(item.principal_id != self.principal_id or item.tenant_id != self.tenant_id for item in self.memory_items):
            raise ValueError("memory must belong to the session principal and tenant")
        if len(self.last_citation_ids) != len(set(self.last_citation_ids)):
            raise ValueError("last_citation_ids must not contain duplicates")
        return self


class ConversationTurn(ContractModel):
    """Audit-safe summary of one user turn and its response."""

    turn_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    user_message: str = Field(min_length=1)
    turn_type: TurnType
    standalone_question: str = Field(min_length=1)
    selected_skill_id: str | None = None
    tool_calls: list["ToolCallRecord"] = Field(default_factory=list)
    response_status: ResponseStatus
    answer_summary: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)

    @field_validator("created_at")
    @classmethod
    def timestamp_is_aware(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("created_at must include timezone information")
        return value

    @model_validator(mode="after")
    def citation_ids_are_unique(self) -> Self:
        if len(self.citation_ids) != len(set(self.citation_ids)):
            raise ValueError("citation_ids must not contain duplicates")
        return self


class Citation(ContractModel):
    """Evidence returned by a read tool."""

    citation_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    score: float = Field(ge=0.0)
    metadata: dict[str, str] = Field(default_factory=dict)


class ToolResult(ContractModel):
    """Typed, untrusted output from one assistant tool."""

    tool_name: str = Field(min_length=1)
    query: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    restricted: bool = False
    no_evidence: bool = False
    conflicts: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def result_flags_are_consistent(self) -> Self:
        citation_ids = [citation.citation_id for citation in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("tool result citation IDs must be unique")
        if self.no_evidence and self.citations:
            raise ValueError("a no-evidence result cannot contain citations")
        return self


class ToolCallRecord(ContractModel):
    """Audit-safe record of one tool invocation."""

    call_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_status: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class PermissionDecision(ContractModel):
    """Application decision for one planned tool call."""

    allowed: bool
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    reason_code: str = Field(min_length=1)


class RecoveryDecision(ContractModel):
    """Safe next action after deterministic verification and policy checks."""

    action: RecoveryAction
    reason_code: str = Field(min_length=1)
    retryable: bool = False
    human_review_required: bool = False


class IntentDecision(ContractModel):
    """Model or rule output for turn interpretation."""

    turn_type: TurnType
    intent: str = Field(min_length=1)
    skill_id: str | None = None
    standalone_question: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = Field(min_length=1)
    follow_up_context: str | None = None


class PlanStep(ContractModel):
    """One proposed read-tool call."""

    step_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    required: bool = True


class AssistantPlan(ContractModel):
    """Provider plan before application validation."""

    steps: list[PlanStep] = Field(default_factory=list)
    repairs: list[str] = Field(default_factory=list)


class ResponseSection(ContractModel):
    """One named answer section."""

    section_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    content: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)


class DraftResponse(ContractModel):
    """Provider output before deterministic safety gating."""

    answer: str = Field(min_length=1)
    sections: list[ResponseSection] = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def sections_are_unique(self) -> Self:
        section_ids = [section.section_id for section in self.sections]
        if len(section_ids) != len(set(section_ids)):
            raise ValueError("response section IDs must be unique")
        return self


class GroundingVerification(ContractModel):
    """Deterministic verification result for a provider draft."""

    supported: bool
    confidence: float = Field(ge=0.0, le=1.0)
    citation_coverage: float = Field(ge=0.0, le=1.0)
    missing_sections: list[str] = Field(default_factory=list)
    invalid_citation_ids: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)


class EscalationRecord(ContractModel):
    """Human review request without hidden side effects."""

    reason_code: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    owner: str = Field(min_length=1)
    required_context: list[str] = Field(default_factory=list)


class AssistantResponse(ContractModel):
    """Final safe response returned by the harness."""

    schema_version: str = "assistant-response.v1"
    response_id: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    status: ResponseStatus
    answer: str = Field(min_length=1)
    selected_skill_id: str | None = None
    intent: str = Field(min_length=1)
    sections: list[ResponseSection] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    safety_flags: list[SafetyFlag] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    escalation: EscalationRecord | None = None
    verification: GroundingVerification | None = None
    recovery: RecoveryDecision | None = None
    follow_up_context: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)
    created_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def response_is_safe(self) -> Self:
        citation_ids = {citation.citation_id for citation in self.citations}
        section_ids = {section.section_id for section in self.sections}
        if any(citation_id not in citation_ids for section in self.sections for citation_id in section.citation_ids):
            raise ValueError("every section citation must exist in the response citations")
        if self.status == ResponseStatus.ESCALATED and self.escalation is None:
            raise ValueError("escalated responses require an escalation record")
        if self.status == ResponseStatus.GROUNDED and not self.citations:
            raise ValueError("grounded responses require citations")
        if self.status == ResponseStatus.GROUNDED and self.safety_flags:
            raise ValueError("grounded responses cannot contain safety flags")
        if len(section_ids) != len(self.sections):
            raise ValueError("response section IDs must be unique")
        return self


class AuditEvent(ContractModel):
    """Structured audit event. It excludes raw prompts and evidence text."""

    schema_version: str = "assistant-audit.v1"
    event_id: str = Field(min_length=1)
    event_type: str = Field(min_length=1)
    occurred_at: datetime = Field(default_factory=utc_now)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turn_id: str = Field(min_length=1)
    response_status: ResponseStatus | None = None
    safety_flags: list[SafetyFlag] = Field(default_factory=list)
    tool_names: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class HarnessConfig(ContractModel):
    """Deterministic policy thresholds for the harness."""

    high_confidence_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    minimum_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    minimum_context_length: int = Field(default=8, ge=1)
    max_plan_steps: int = Field(default=3, ge=1, le=10)
    max_memory_items: int = Field(default=8, ge=1, le=100)
    max_context_characters: int = Field(default=12000, ge=256, le=100000)


ConversationTurn.model_rebuild()
