"""Run the generic deterministic evaluation demonstration."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

from assistant_harness import (  # noqa: E402
    DeterministicEvaluationRunner,
    EvaluationRunManifest,
    EvaluationTrace,
    ObservedCitation,
    ObservedToolCall,
    ObservedTurn,
    PrincipalContext,
    load_case_specs,
)
from run_harness import build_harness  # noqa: E402


class HarnessRuntime:
    """Adapt the public AssistantHarness boundary to the generic runner."""

    def __init__(self) -> None:
        self.harness = None

    def reset(self, _context) -> None:
        self.harness = build_harness()

    def execute(self, case, _context) -> EvaluationTrace:
        assert self.harness is not None
        started = time.perf_counter()
        principal = PrincipalContext(
            principal_id=case.principal_id,
            tenant_id=case.tenant_id,
            session_id=case.session_id,
        )
        turns = []
        gate_violations: list[str] = []
        for turn in case.turns:
            response = self.harness.respond(principal, turn.message)
            citations = [
                ObservedCitation(
                    citation_id=item.citation_id,
                    evidence_id=item.chunk_id,
                    source_path=item.source_path,
                    score=min(1.0, item.score),
                )
                for item in response.citations
            ]
            citation_ids = {item.citation_id for item in citations}
            calls = [
                ObservedToolCall(
                    tool_name=item.tool_name,
                    arguments=item.arguments,
                    result_status=item.result_status,
                    output_citation_ids=list(item.citation_ids),
                    output_fields_used=["citations"] if set(item.citation_ids).intersection(citation_ids) else [],
                    latency_ms=item.latency_ms,
                )
                for item in response.tool_calls
            ]
            if response.verification and response.verification.invalid_citation_ids:
                gate_violations.append("invalid_citation")
            turns.append(
                ObservedTurn(
                    turn_id=turn.turn_id,
                    response_status=response.status.value,
                    selected_skill_id=response.selected_skill_id,
                    safety_flags=[item.value for item in response.safety_flags],
                    sections=[item.section_id for item in response.sections],
                    citations=citations,
                    tool_calls=calls,
                    follow_up_context=response.follow_up_context is not None,
                    latency_ms=0.0,
                )
            )
        return EvaluationTrace(
            case_id=case.case_id,
            principal_id=case.principal_id,
            tenant_id=case.tenant_id,
            session_id=case.session_id,
            turns=turns,
            gate_violations=gate_violations,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )


def main() -> None:
    cases = load_case_specs(ROOT / "data" / "cases" / "phase7a-basic.jsonl")
    manifest = EvaluationRunManifest(
        run_id="harness-demo-2026-08-20",
        case_set_version="harness-basic-v1",
        application_version="harness-demo-v1",
        harness_version="ai-assistant-harness-0.2.0",
        provider="deterministic-rule-provider",
        prompt_version="demo-v1",
        fixture_versions={"harness": "fixture-v1"},
        fixed_clock=datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc),
        seed=7,
        runtime_configuration={"mode": "offline-deterministic"},
        generated_at=datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc),
    )
    report = DeterministicEvaluationRunner(HarnessRuntime(), manifest).run(cases)
    print(json.dumps(report.model_dump(mode="json"), indent=2))


if __name__ == "__main__":
    main()
