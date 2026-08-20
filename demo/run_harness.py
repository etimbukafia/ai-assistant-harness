"""Run a small offline harness demonstration."""

from __future__ import annotations

import json
from pathlib import Path
import sys

from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from assistant_harness import (  # noqa: E402
    AssistantHarness,
    Citation,
    DeterministicAssistantProvider,
    PrincipalContext,
    SkillDefinition,
    ToolDefinition,
    ToolRegistry,
    ToolResult,
)


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1)


def search(_principal: PrincipalContext, arguments: SearchArguments) -> ToolResult:
    if "restricted" in arguments.query.lower():
        return ToolResult(
            tool_name="search_evidence",
            query=arguments.query,
            restricted=True,
            no_evidence=True,
        )
    return ToolResult(
        tool_name="search_evidence",
        query=arguments.query,
        citations=[
            Citation(
                citation_id="citation_vendor_contract",
                source_path="vendor_contract.md",
                chunk_id="chunk_contract_1",
                text="The contract requires a current insurance certificate.",
                score=0.95,
            )
        ],
        confidence=0.95,
    )


def build_harness() -> AssistantHarness:
    return AssistantHarness(
        skills=[
            SkillDefinition(
                skill_id="risk_review",
                description="review vendor risk",
                trigger_terms=["risk", "approval", "go-live"],
                required_sections=["summary", "evidence", "uncertainty", "next_step"],
                allowed_tools=["search_evidence"],
                high_risk=True,
            )
        ],
        tools=ToolRegistry(
            [
                ToolDefinition(
                    name="search_evidence",
                    description="Search permissioned evidence.",
                    argument_model=SearchArguments,
                    handler=search,
                )
            ]
        ),
        provider=DeterministicAssistantProvider(),
    )


def main() -> None:
    harness = build_harness()
    principal = PrincipalContext(
        principal_id="user_1",
        tenant_id="tenant_1",
        session_id="demo_session",
    )
    messages = ["Review vendor risk", "What about the insurance?"]
    for message in messages:
        response = harness.respond(principal, message)
        print(json.dumps(response.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
