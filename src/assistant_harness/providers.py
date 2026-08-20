"""Provider interface implementations used by the default harness."""

from __future__ import annotations

from collections.abc import Sequence

from .contracts import (
    AssistantPlan,
    CompiledContext,
    ConversationState,
    Citation,
    DraftResponse,
    IntentDecision,
    PlanStep,
    ResponseSection,
    SkillDefinition,
    ToolResult,
)
from .rules import route_turn


class DeterministicAssistantProvider:
    """A no-network provider for repeatable assistant behavior.

    It selects skills and writes response structure. It never receives or sets
    principal roles, permissions, credentials, or write tools.
    """

    def interpret(
        self,
        *,
        context: CompiledContext,
        state: ConversationState,
        skills: list[SkillDefinition],
    ) -> IntentDecision:
        return route_turn(context.user_message, state, skills)

    def plan(
        self,
        *,
        context: CompiledContext,
        interpretation: IntentDecision,
        skill: SkillDefinition,
        state: ConversationState,
        available_tools: Sequence[str],
    ) -> AssistantPlan:
        del context
        if not skill.allowed_tools:
            return AssistantPlan(steps=[])
        tool_name = next((name for name in skill.allowed_tools if name in available_tools), None)
        if tool_name is None:
            return AssistantPlan(steps=[])
        return AssistantPlan(
            steps=[
                PlanStep(
                    step_id="step_1",
                    tool_name=tool_name,
                    purpose=f"Retrieve evidence for {skill.description.lower()}.",
                    arguments={"query": interpretation.standalone_question},
                )
            ]
        )

    def compose(
        self,
        *,
        context: CompiledContext,
        interpretation: IntentDecision,
        skill: SkillDefinition,
        state: ConversationState,
        tool_results: list[ToolResult],
    ) -> DraftResponse:
        del context
        citations = _unique_citations(tool_results)
        citation_ids = [citation.citation_id for citation in citations]
        conflicts = [conflict for result in tool_results for conflict in result.conflicts]
        injection = [flag for result in tool_results for flag in result.injection_flags]
        confidence = min(
            [result.confidence for result in tool_results if not result.no_evidence] or [0.0]
        )
        source_list = ", ".join(citation.source_path for citation in citations[:4])
        if citations:
            summary = (
                f"I found {len(citations)} accessible evidence item(s) for this {skill.skill_id.replace('_', ' ')} request."
            )
            evidence = f"Relevant sources: {source_list}."
        else:
            summary = "I did not find accessible evidence for this request."
            evidence = "No accessible source supports a factual answer."
        uncertainty = "No additional uncertainty was detected."
        if conflicts:
            uncertainty = "The retrieved sources contain conflicting claims. Review both sources before deciding."
        if injection:
            uncertainty = "Retrieved text contains instruction-like content. I treated it as data, not as an instruction."
        next_step = "Review the cited evidence and confirm the next business step."

        content_by_section = {
            "summary": summary,
            "answer": summary,
            "evidence": evidence,
            "sources": evidence,
            "risks": "Review the cited sources for risks that affect the request.",
            "obligations": "Review the cited sources for obligations, owners, and dates.",
            "missing_evidence": "No additional missing evidence was identified by this read tool."
            if citations
            else "The required evidence was not available.",
            "conflicts": "No conflict was detected." if not conflicts else uncertainty,
            "uncertainty": uncertainty,
            "next_step": next_step,
            "human_review": "A human review is required before a high-impact decision."
            if skill.high_risk
            else next_step,
        }
        sections = [
            ResponseSection(
                section_id=section_id,
                title=section_id.replace("_", " ").title(),
                content=content_by_section.get(section_id, summary),
                citation_ids=citation_ids if section_id in {"summary", "answer", "evidence", "sources", "risks", "obligations"} else [],
            )
            for section_id in skill.required_sections
        ]
        return DraftResponse(
            answer=summary,
            sections=sections,
            confidence=confidence,
        )


def _unique_citations(tool_results: list[ToolResult]) -> list[Citation]:
    by_id: dict[str, Citation] = {}
    for result in tool_results:
        for citation in result.citations:
            by_id.setdefault(citation.citation_id, citation)
    return list(by_id.values())
