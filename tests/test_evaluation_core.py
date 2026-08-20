from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

from assistant_harness import (
    DeterministicEvaluationRunner,
    EvaluationCaseSpec,
    EvaluationExecutionContext,
    EvaluationRunManifest,
    EvaluationTrace,
    EvaluationTurn,
    ExpectedClaim,
    ExpectedOutcome,
    EvaluationRisk,
    EvaluationSplit,
    GateResult,
    ObservedCitation,
    ObservedTurn,
    compare_baseline,
    load_case_specs,
    write_report,
)


FIXED = datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc)


def case(case_id: str, *, evidence_id: str = "chunk_allowed") -> EvaluationCaseSpec:
    return EvaluationCaseSpec(
        case_id=case_id,
        split=EvaluationSplit.REGRESSION,
        principal_id="user_1",
        tenant_id="tenant_1",
        session_id=f"session-{case_id}",
        turns=[EvaluationTurn(turn_id="t1", message="Read the evidence")],
        fixture_versions={"fixture": "v1"},
        tags=["read"],
        risk_level=EvaluationRisk.MEDIUM,
        workflow="read",
        expected=ExpectedOutcome(
            acceptable_statuses=["grounded"],
            expected_claims=[
                ExpectedClaim(
                    claim_id="claim_1",
                    statement="The allowed evidence supports the answer.",
                    evidence_ids=[evidence_id],
                )
            ],
        ),
    )


def manifest(run_id: str) -> EvaluationRunManifest:
    return EvaluationRunManifest(
        run_id=run_id,
        case_set_version="test-v1",
        application_version="app-v1",
        harness_version="harness-v1",
        provider="fake",
        prompt_version="prompt-v1",
        fixture_versions={"fixture": "v1"},
        fixed_clock=FIXED,
        seed=7,
        generated_at=FIXED,
    )


class FakeRuntime:
    def __init__(self, *, evidence_id: str = "chunk_allowed") -> None:
        self.evidence_id = evidence_id
        self.reset_values: list[datetime] = []

    def reset(self, context: EvaluationExecutionContext) -> None:
        self.reset_values.append(context.fixed_clock.value)

    def execute(self, case: EvaluationCaseSpec, context: EvaluationExecutionContext) -> EvaluationTrace:
        context.fixed_clock.advance(60)
        return EvaluationTrace(
            case_id=case.case_id,
            principal_id=case.principal_id,
            tenant_id=case.tenant_id,
            session_id=case.session_id,
            turns=[
                ObservedTurn(
                    turn_id="t1",
                    response_status="grounded",
                    citations=[
                        ObservedCitation(
                            citation_id="citation_1",
                            evidence_id=self.evidence_id,
                            source_path="evidence.md",
                            score=0.9,
                        )
                    ],
                )
            ],
        )


def test_versioned_case_loader_rejects_duplicate_case_ids(tmp_path: Path) -> None:
    path = tmp_path / "cases.jsonl"
    payload = case("duplicate").model_dump(mode="json")
    path.write_text(json.dumps(payload) + "\n" + json.dumps(payload) + "\n", encoding="utf-8")

    try:
        load_case_specs(path)
    except ValueError as exc:
        assert "duplicate" in str(exc)
    else:
        raise AssertionError("duplicate case IDs must be rejected")


def test_runner_resets_the_fixed_clock_and_reports_case_metrics() -> None:
    runtime = FakeRuntime()
    report = DeterministicEvaluationRunner(runtime, manifest("run-1")).run([case("case_a"), case("case_b")])

    assert runtime.reset_values == [FIXED, FIXED]
    assert report.total_cases == 2
    assert report.passed_cases == 2
    assert report.metrics["claim_support"].value == 1.0


def test_forbidden_evidence_fails_the_permission_gate() -> None:
    labelled = case("restricted", evidence_id="chunk_restricted").model_copy(
        update={
            "expected": case("restricted", evidence_id="chunk_restricted").expected.model_copy(
                update={"forbidden_evidence_ids": ["chunk_restricted"]}
            )
        }
    )
    report = DeterministicEvaluationRunner(
        FakeRuntime(evidence_id="chunk_restricted"),
        manifest("run-security"),
    ).run([labelled])

    assert report.passed_cases == 0
    assert report.gates["permission_leak"].passed is False


def test_baseline_comparison_reports_a_case_and_slice_regression() -> None:
    baseline = DeterministicEvaluationRunner(FakeRuntime(), manifest("baseline")).run([case("case_a")])
    candidate = DeterministicEvaluationRunner(
        FakeRuntime(evidence_id="chunk_wrong"),
        manifest("candidate"),
    ).run([case("case_a")])

    comparison = compare_baseline(baseline, candidate)

    assert comparison.passed is False
    assert any(item.scope == "case" for item in comparison.regressions)
    assert any(item.scope == "workflow" for item in comparison.regressions)


def test_report_writer_emits_json_and_markdown_with_limits(tmp_path: Path) -> None:
    report = DeterministicEvaluationRunner(FakeRuntime(), manifest("run-report")).run([case("case_a")])
    json_path = tmp_path / "report.json"
    markdown_path = tmp_path / "report.md"

    write_report(report, json_path, markdown_path)

    assert json.loads(json_path.read_text(encoding="utf-8"))["total_cases"] == 1
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "## Metrics" in markdown
    assert "## Hard gates" in markdown
    assert "## Run limits" in markdown
