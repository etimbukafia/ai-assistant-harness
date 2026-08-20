"""Deterministic grounding verification for assistant drafts."""

from __future__ import annotations

from .contracts import (
    DraftResponse,
    GroundingVerification,
    SkillDefinition,
    ToolResult,
)


def verify_draft(
    *,
    draft: DraftResponse,
    skill: SkillDefinition,
    tool_results: list[ToolResult],
) -> GroundingVerification:
    """Check required sections and citation membership before safety gating."""

    returned_ids = {citation.citation_id for result in tool_results for citation in result.citations}
    cited_ids = {citation_id for section in draft.sections for citation_id in section.citation_ids}
    actual_sections = {section.section_id for section in draft.sections}
    missing_sections = sorted(set(skill.required_sections) - actual_sections)
    invalid_citation_ids = sorted(cited_ids - returned_ids)
    cited_sections = sum(bool(section.citation_ids) for section in draft.sections if section.section_id in skill.required_sections)
    coverage = cited_sections / len(skill.required_sections) if skill.required_sections else 0.0
    confidence = min(
        [draft.confidence, *[result.confidence for result in tool_results if not result.no_evidence]]
        or [0.0]
    )
    reasons: list[str] = []
    if not returned_ids:
        reasons.append("no tool citation was returned")
    if missing_sections:
        reasons.append("required response sections are missing")
    if invalid_citation_ids:
        reasons.append("the draft contains citations outside the tool result")
    supported = bool(returned_ids) and not missing_sections and not invalid_citation_ids
    return GroundingVerification(
        supported=supported,
        confidence=confidence,
        citation_coverage=coverage,
        missing_sections=missing_sections,
        invalid_citation_ids=invalid_citation_ids,
        reasons=reasons,
    )

