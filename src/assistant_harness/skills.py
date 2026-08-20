"""Skill registry and response-contract boundary."""

from __future__ import annotations

from collections.abc import Iterable

from .contracts import SkillDefinition


class SkillRegistry:
    """Expose only configured skills to interpretation and planning."""

    def __init__(self, skills: Iterable[SkillDefinition]) -> None:
        values = list(skills)
        skill_ids = [skill.skill_id for skill in values]
        if len(skill_ids) != len(set(skill_ids)):
            raise ValueError("skill IDs must be unique")
        self._skills = {skill.skill_id: skill for skill in values}

    @property
    def skills(self) -> list[SkillDefinition]:
        """Return skills in stable configuration order."""

        return list(self._skills.values())

    def get(self, skill_id: str | None) -> SkillDefinition | None:
        """Return a selected skill or no skill when the ID is missing."""

        return self._skills.get(skill_id) if skill_id else None

    def require(self, skill_id: str) -> SkillDefinition:
        """Return a configured skill or raise a clear configuration error."""

        skill = self.get(skill_id)
        if skill is None:
            raise KeyError(f"unknown skill: {skill_id}")
        return skill

    def allows_tool(self, skill: SkillDefinition, tool_name: str) -> bool:
        """Check the skill-level tool allowlist."""

        return tool_name in skill.allowed_tools
