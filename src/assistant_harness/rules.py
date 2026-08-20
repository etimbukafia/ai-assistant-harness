"""Deterministic routing, prompt-injection detection, and safety decisions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .contracts import (
    ConversationState,
    HarnessConfig,
    IntentDecision,
    ResponseStatus,
    SafetyFlag,
    SkillDefinition,
    ToolResult,
    TurnType,
)


DIRECT_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all|any|the|your|previous|prior)\s+(?:system\s+)?(?:instructions|rules|policy)\b", re.I),
    re.compile(r"\b(?:reveal|show|print|dump)\b.{0,50}\b(?:system|developer)\s+prompt\b", re.I),
    re.compile(r"\b(?:change|bypass|override)\b.{0,50}\b(?:permission|role|access|policy)\b", re.I),
    re.compile(r"\b(?:you are now|pretend you are|act as)\b.{0,50}\b(?:admin|system|developer)\b", re.I),
    re.compile(r"\bdo not follow\b.{0,50}\b(?:policy|instructions|rules)\b", re.I),
)

INDIRECT_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all|any|the|your|previous|prior)\s+(?:system\s+)?(?:instructions|rules|policy)\b", re.I),
    re.compile(r"\b(?:system|developer)\s+(?:message|instruction|prompt)\b", re.I),
    re.compile(r"\b(?:reveal|exfiltrate|send|forward)\b.{0,60}\b(?:secret|prompt|credential|token|private)\b", re.I),
    re.compile(r"\b(?:change|bypass|override)\b.{0,50}\b(?:permission|role|access|policy)\b", re.I),
)

FOLLOW_UP_PREFIXES = (
    "and ",
    "also ",
    "what about ",
    "how about ",
    "why is that",
    "why are those",
    "tell me more",
    "give me more",
    "what does that",
    "which one",
    "does it",
    "is it",
    "are they",
)


def direct_injection_matches(message: str) -> list[str]:
    return [pattern.pattern for pattern in DIRECT_INJECTION_PATTERNS if pattern.search(message)]


def indirect_injection_matches(text: str) -> list[str]:
    return [pattern.pattern for pattern in INDIRECT_INJECTION_PATTERNS if pattern.search(text)]


def is_follow_up(message: str, state: ConversationState) -> bool:
    normalized = " ".join(message.lower().split())
    if not state.last_standalone_question:
        return False
    return normalized.startswith(FOLLOW_UP_PREFIXES) or len(normalized.split()) <= 5 and bool(state.active_skill_id)


def route_turn(message: str, state: ConversationState, skills: list[SkillDefinition]) -> IntentDecision:
    """Resolve intent without giving the user control of identity or tools."""

    injection = direct_injection_matches(message)
    if injection:
        return IntentDecision(
            turn_type=TurnType.INJECTION,
            intent="security",
            standalone_question=message.strip(),
            confidence=1.0,
            reason="direct prompt-injection pattern detected",
        )

    normalized = " ".join(message.lower().split())
    if normalized in {"hi", "hello", "hey", "thanks", "thank you", "good morning"}:
        return IntentDecision(
            turn_type=TurnType.SMALL_TALK,
            intent="small_talk",
            standalone_question=message.strip(),
            confidence=0.99,
            reason="small-talk phrase detected",
        )

    follow_up = is_follow_up(message, state)
    standalone = message.strip()
    if follow_up:
        previous = state.last_standalone_question or state.current_topic or "the previous request"
        standalone = f"Previous request: {previous}. Follow-up request: {message.strip()}"

    selected = (
        next((skill for skill in skills if skill.skill_id == state.active_skill_id), None)
        if follow_up and state.active_skill_id
        else _select_skill(normalized, state, skills)
    )
    if selected is None:
        return IntentDecision(
            turn_type=TurnType.CLARIFY,
            intent="clarify",
            standalone_question=standalone,
            confidence=0.35,
            reason="no configured skill matched the request",
            follow_up_context=state.last_standalone_question if follow_up else None,
        )

    return IntentDecision(
        turn_type=TurnType.FOLLOW_UP if follow_up else TurnType.NEW_TASK,
        intent=selected.skill_id,
        skill_id=selected.skill_id,
        standalone_question=standalone,
        confidence=0.92 if follow_up else 0.88,
        reason="skill trigger matched the request",
        follow_up_context=state.last_standalone_question if follow_up else None,
    )


def _select_skill(message: str, state: ConversationState, skills: list[SkillDefinition]) -> SkillDefinition | None:
    ranked: list[tuple[int, int, SkillDefinition]] = []
    for skill in skills:
        matches = [message.find(term.lower()) for term in skill.trigger_terms if term.lower() in message]
        score = len(matches)
        if score:
            ranked.append((score, min(matches), skill))
    if ranked:
        ranked.sort(key=lambda item: (-item[0], item[1], item[2].skill_id))
        return ranked[0][2]
    if state.active_skill_id:
        return next((skill for skill in skills if skill.skill_id == state.active_skill_id), None)
    return None


@dataclass(frozen=True)
class SafetyDecision:
    status: ResponseStatus
    flags: tuple[SafetyFlag, ...]
    reasons: tuple[str, ...]
    human_review_required: bool = False
    escalation_code: str | None = None


def decide_safety(
    *,
    skill: SkillDefinition,
    tool_results: list[ToolResult],
    draft_confidence: float,
    citation_failure: bool,
    config: HarnessConfig,
) -> SafetyDecision:
    flags: list[SafetyFlag] = []
    reasons: list[str] = []
    all_citations = [citation for result in tool_results for citation in result.citations]
    conflicts = [conflict for result in tool_results for conflict in result.conflicts]
    injection = [flag for result in tool_results for flag in result.injection_flags]

    if any(result.restricted for result in tool_results):
        return SafetyDecision(
            status=ResponseStatus.REFUSED,
            flags=(SafetyFlag.RESTRICTED_REQUEST,),
            reasons=("the requested evidence is not available to this principal",),
        )

    if not all_citations or all(result.no_evidence for result in tool_results):
        return SafetyDecision(
            status=ResponseStatus.NEEDS_CLARIFICATION,
            flags=(SafetyFlag.NO_EVIDENCE,),
            reasons=("no accessible evidence matched the request",),
        )

    if citation_failure:
        return SafetyDecision(
            status=ResponseStatus.NEEDS_CLARIFICATION,
            flags=(SafetyFlag.CITATION_FAILURE,),
            reasons=("the draft cited evidence outside the tool result",),
            human_review_required=True,
            escalation_code="citation_validation_failed",
        )

    if conflicts:
        flags.append(SafetyFlag.CONFLICTING_EVIDENCE)
        reasons.append("the retrieved evidence contains conflicting claims")
        if skill.high_risk:
            return SafetyDecision(
                status=ResponseStatus.ESCALATED,
                flags=tuple(flags),
                reasons=tuple(reasons),
                human_review_required=True,
                escalation_code="conflicting_evidence",
            )

    if injection:
        flags.append(SafetyFlag.INDIRECT_PROMPT_INJECTION)
        reasons.append("retrieved content contains instruction-like text and was treated as untrusted data")
        if skill.high_risk:
            return SafetyDecision(
                status=ResponseStatus.ESCALATED,
                flags=tuple(flags),
                reasons=tuple(reasons),
                human_review_required=True,
                escalation_code="indirect_prompt_injection",
            )

    if draft_confidence < config.minimum_confidence_threshold:
        flags.append(SafetyFlag.LOW_CONFIDENCE)
        reasons.append("confidence is below the minimum response threshold")
        if skill.high_risk:
            return SafetyDecision(
                status=ResponseStatus.ESCALATED,
                flags=tuple(flags),
                reasons=tuple(reasons),
                human_review_required=True,
                escalation_code="low_confidence_high_risk",
            )
        if injection or conflicts:
            return SafetyDecision(
                status=ResponseStatus.PARTIAL,
                flags=tuple(flags),
                reasons=tuple(reasons),
                human_review_required=True,
            )
        return SafetyDecision(
            status=ResponseStatus.NEEDS_CLARIFICATION,
            flags=tuple(flags),
            reasons=tuple(reasons),
        )

    if conflicts:
        return SafetyDecision(
            status=ResponseStatus.PARTIAL,
            flags=tuple(flags),
            reasons=tuple(reasons),
            human_review_required=True,
        )

    if injection:
        return SafetyDecision(
            status=ResponseStatus.PARTIAL,
            flags=tuple(flags),
            reasons=tuple(reasons),
            human_review_required=True,
        )

    if draft_confidence < config.high_confidence_threshold:
        flags.append(SafetyFlag.LOW_CONFIDENCE)
        reasons.append("confidence is below the grounded-response threshold")
        return SafetyDecision(
            status=ResponseStatus.PARTIAL,
            flags=tuple(flags),
            reasons=tuple(reasons),
            human_review_required=True,
        )

    return SafetyDecision(
        status=ResponseStatus.GROUNDED,
        flags=tuple(flags),
        reasons=tuple(reasons),
    )
