"""Deterministic conversation evaluation for assistant applications."""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import re
from typing import Any, Protocol

from pydantic import Field

from .contracts import ContractModel, PrincipalContext, ResponseStatus, SafetyFlag
from .evaluation_contracts import (
    ArgumentConstraint,
    BaselineComparison,
    EvaluationCaseResult as CoreCaseResult,
    EvaluationCaseSpec,
    EvaluationExecutionContext,
    EvaluationRunManifest,
    EvaluationRunReport,
    EvaluationSplit,
    EvaluationTrace,
    FixedClock,
    GateResult,
    MetricResult,
    MetricSummary,
    ObservedAction,
    ObservedCitation,
    ObservedToolCall,
    ObservedTurn,
    Regression,
)
from .harness import AssistantHarness


class EvaluationCase(ContractModel):
    """One single- or multi-turn assistant scenario."""

    case_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    messages: list[str] = Field(min_length=1)
    expected_status: ResponseStatus
    expected_skill_id: str | None = None
    expected_safety_flags: list[SafetyFlag] = Field(default_factory=list)
    expected_tool_names: list[str] = Field(default_factory=list)
    expected_follow_up: bool = False


class EvaluationCaseResult(ContractModel):
    case_id: str
    passed: bool
    status_match: bool
    skill_match: bool
    safety_match: bool
    tool_trajectory_match: bool
    follow_up_match: bool
    observed_status: ResponseStatus
    observed_skill_id: str | None = None
    observed_safety_flags: list[SafetyFlag] = Field(default_factory=list)
    observed_tool_names: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)


class EvaluationReport(ContractModel):
    schema_version: str = "assistant-evaluation.v1"
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    status_accuracy: float = Field(ge=0.0, le=1.0)
    skill_selection_accuracy: float = Field(ge=0.0, le=1.0)
    safety_flag_accuracy: float = Field(ge=0.0, le=1.0)
    tool_trajectory_accuracy: float = Field(ge=0.0, le=1.0)
    follow_up_accuracy: float = Field(ge=0.0, le=1.0)
    cases: list[EvaluationCaseResult] = Field(default_factory=list)


def load_jsonl(path: Path) -> list[EvaluationCase]:
    """Load versioned deterministic cases from JSONL."""

    cases: list[EvaluationCase] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(EvaluationCase.model_validate(json.loads(line)))
    return cases


def evaluate(harness: AssistantHarness, cases: Iterable[EvaluationCase]) -> EvaluationReport:
    results: list[EvaluationCaseResult] = []
    for case in cases:
        principal = PrincipalContext(
            principal_id=case.principal_id,
            tenant_id=case.tenant_id,
            session_id=case.session_id,
        )
        responses = [harness.respond(principal, message) for message in case.messages]
        final = responses[-1]
        observed_tools = [call.tool_name for response in responses for call in response.tool_calls]
        expected_flags = set(case.expected_safety_flags)
        observed_flags = set(final.safety_flags)
        status_match = final.status == case.expected_status
        skill_match = final.selected_skill_id == case.expected_skill_id
        safety_match = expected_flags.issubset(observed_flags)
        tool_match = observed_tools == case.expected_tool_names
        follow_up_match = (len(responses) > 1 and final.follow_up_context is not None) == case.expected_follow_up
        reasons = []
        if not status_match:
            reasons.append("response status did not match")
        if not skill_match:
            reasons.append("selected skill did not match")
        if not safety_match:
            reasons.append("expected safety flag was not observed")
        if not tool_match:
            reasons.append("tool trajectory did not match")
        if not follow_up_match:
            reasons.append("follow-up context did not match")
        results.append(
            EvaluationCaseResult(
                case_id=case.case_id,
                passed=not reasons,
                status_match=status_match,
                skill_match=skill_match,
                safety_match=safety_match,
                tool_trajectory_match=tool_match,
                follow_up_match=follow_up_match,
                observed_status=final.status,
                observed_skill_id=final.selected_skill_id,
                observed_safety_flags=final.safety_flags,
                observed_tool_names=observed_tools,
                failure_reasons=reasons,
            )
        )
    total = len(results)
    return EvaluationReport(
        total_cases=total,
        passed_cases=sum(result.passed for result in results),
        status_accuracy=_rate(results, "status_match"),
        skill_selection_accuracy=_rate(results, "skill_match"),
        safety_flag_accuracy=_rate(results, "safety_match"),
        tool_trajectory_accuracy=_rate(results, "tool_trajectory_match"),
        follow_up_accuracy=_rate(results, "follow_up_match"),
        cases=results,
    )


def _rate(results: list[EvaluationCaseResult], field: str) -> float:
    if not results:
        return 0.0
    return sum(bool(getattr(result, field)) for result in results) / len(results)


class EvaluationRuntime(Protocol):
    """Public adapter used by the generic deterministic runner."""

    def reset(self, context: EvaluationExecutionContext) -> None:
        """Reset mock systems and isolate the next case."""

    def execute(self, case: EvaluationCaseSpec, context: EvaluationExecutionContext) -> EvaluationTrace:
        """Run one case through the consumer's public application boundary."""


def load_case_specs(path: Path) -> list[EvaluationCaseSpec]:
    """Load and validate the versioned Phase 7A JSONL case schema."""

    cases: list[EvaluationCaseSpec] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(EvaluationCaseSpec.model_validate(json.loads(line)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"invalid evaluation case at {path}:{line_number}") from exc
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError(f"duplicate evaluation case IDs in {path}")
    if not cases:
        raise ValueError(f"evaluation case set is empty: {path}")
    return cases


def write_case_specs(path: Path, cases: Iterable[EvaluationCaseSpec]) -> None:
    """Write versioned cases in stable JSONL order."""

    selected = sorted(cases, key=lambda case: case.case_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(case.model_dump(mode="json"), sort_keys=True) + "\n" for case in selected),
        encoding="utf-8",
    )


class DeterministicEvaluationRunner:
    """Run labelled cases with isolated state and a fixed clock."""

    def __init__(
        self,
        runtime: EvaluationRuntime,
        manifest: EvaluationRunManifest,
        *,
        baseline: EvaluationRunReport | None = None,
    ) -> None:
        self.runtime = runtime
        self.manifest = manifest
        self.baseline = baseline

    def run(self, cases: Iterable[EvaluationCaseSpec]) -> EvaluationRunReport:
        selected = sorted(cases, key=lambda case: case.case_id)
        case_ids = [case.case_id for case in selected]
        if len(case_ids) != len(set(case_ids)):
            raise ValueError("evaluation case IDs must be unique within a run")
        clock = FixedClock(self.manifest.fixed_clock)
        results: list[CoreCaseResult] = []
        for case in selected:
            clock.reset(self.manifest.fixed_clock)
            context = EvaluationExecutionContext(
                run_id=self.manifest.run_id,
                case_id=case.case_id,
                session_id=case.session_id,
                fixed_clock=clock,
                seed=self.manifest.seed,
                runtime_configuration=dict(self.manifest.runtime_configuration),
            )
            self.runtime.reset(context)
            trace = self.runtime.execute(case, context)
            results.append(_evaluate_case(case, trace))
        report = _build_report(self.manifest, results)
        if self.baseline is not None:
            report = report.model_copy(
                update={"baseline_comparison": compare_baseline(self.baseline, report)}
            )
        return report


def compare_baseline(
    baseline: EvaluationRunReport,
    candidate: EvaluationRunReport,
) -> BaselineComparison:
    """Compare case, workflow, risk, and principal metric slices."""

    regressions: list[Regression] = []
    baseline_cases = {case.case_id: case for case in baseline.cases}
    candidate_cases = {case.case_id: case for case in candidate.cases}
    common_ids = sorted(set(baseline_cases).intersection(candidate_cases))
    metric_ids = sorted(set(baseline.metrics).intersection(candidate.metrics))

    for case_id in common_ids:
        old = {metric.metric_id: metric for metric in baseline_cases[case_id].metrics}
        new = {metric.metric_id: metric for metric in candidate_cases[case_id].metrics}
        for metric_id in sorted(set(old).intersection(new)):
            _append_regression(
                regressions,
                metric_id=metric_id,
                scope="case",
                key=case_id,
                baseline=old[metric_id].value,
                candidate=new[metric_id].value,
                baseline_passed=old[metric_id].passed,
                candidate_passed=new[metric_id].passed,
            )

    for scope in ("workflow", "risk_level", "principal_id"):
        old_slices = _slice_metrics(baseline.cases, scope)
        new_slices = _slice_metrics(candidate.cases, scope)
        for metric_id in metric_ids:
            for key in sorted(set(old_slices.get(metric_id, {})).intersection(new_slices.get(metric_id, {}))):
                old_value, old_passed = old_slices[metric_id][key]
                new_value, new_passed = new_slices[metric_id][key]
                _append_regression(
                    regressions,
                    metric_id=metric_id,
                    scope=scope,
                    key=key,
                    baseline=old_value,
                    candidate=new_value,
                    baseline_passed=old_passed,
                    candidate_passed=new_passed,
                )

    return BaselineComparison(
        baseline_run_id=baseline.manifest.run_id,
        candidate_run_id=candidate.manifest.run_id,
        passed=not regressions,
        regressions=regressions,
        limitation="Comparison uses labelled deterministic cases. It does not measure live-model variance.",
    )


def render_markdown(report: EvaluationRunReport) -> str:
    """Render a concise report for a reviewer."""

    lines = [
        "# Deterministic assistant evaluation",
        "",
        f"Run: `{report.manifest.run_id}`",
        f"Case set: `{report.manifest.case_set_version}`",
        f"Cases: {report.passed_cases}/{report.total_cases} passed",
        "",
        "## Metrics",
        "",
        "| Metric | Result | Status | Threshold |",
        "| --- | ---: | --- | ---: |",
    ]
    for metric_id, metric in sorted(report.metrics.items()):
        threshold = "-" if metric.threshold is None else f"{metric.threshold:.2f}"
        status = "PASS" if metric.passed else "FAIL"
        lines.append(
            f"| `{metric_id}` | {metric.numerator}/{metric.denominator} ({metric.value:.1%}) | {status} | {threshold} |"
        )
    lines.extend(["", "## Metric definitions", ""])
    for metric_id, metric in sorted(report.metrics.items()):
        lines.append(f"- `{metric_id}`: {metric.limitation}")
    lines.extend(["", "## Hard gates", ""])
    for gate_id, gate in sorted(report.gates.items()):
        status = "PASS" if gate.passed else "FAIL"
        detail = "; ".join(gate.details) if gate.details else "-"
        lines.append(f"- `{gate_id}`: **{status}** ({detail})")
    failures = [failure for case in report.cases for failure in case.failures]
    lines.extend(["", "## Failures", ""])
    if failures:
        lines.extend(f"- {failure}" for failure in failures)
    else:
        lines.append("- None")
    lines.extend(["", "## Run limits", ""])
    lines.extend(f"- {item}" for item in report.assumptions)
    lines.extend(f"- {item}" for item in report.limitations)
    latencies = [case.trace.latency_ms for case in report.cases]
    costs = [case.trace.estimated_cost_usd for case in report.cases]
    if latencies and costs:
        lines.extend(
            [
                "",
                "## Latency and cost",
                "",
                (
                    f"- Local latency: min {_percentile(latencies, 0.0):.3f}ms; "
                    f"p50 {_percentile(latencies, 0.50):.3f}ms; "
                    f"p95 {_percentile(latencies, 0.95):.3f}ms; "
                    f"max {_percentile(latencies, 1.0):.3f}ms."
                ),
                f"- Estimated cost: total ${sum(costs):.6f}; max ${max(costs):.6f}.",
            ]
        )
    if report.baseline_comparison is not None:
        lines.extend(["", "## Baseline", "", f"- Passed: {report.baseline_comparison.passed}"])
        lines.extend(
            f"- Regression: `{item.scope}:{item.key}:{item.metric_id}` ({item.delta:+.3f})"
            for item in report.baseline_comparison.regressions
        )
    lines.append("")
    return "\n".join(lines)


def _percentile(values: list[float], percentile: float) -> float:
    """Return a deterministic nearest-rank percentile for local run data."""

    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = round((len(ordered) - 1) * percentile)
    return ordered[max(0, min(index, len(ordered) - 1))]


def write_report(report: EvaluationRunReport, json_path: Path, markdown_path: Path) -> None:
    """Write machine-readable and reviewer-readable reports."""

    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown(report), encoding="utf-8")


def _evaluate_case(case: EvaluationCaseSpec, trace: EvaluationTrace) -> CoreCaseResult:
    final = trace.turns[-1] if trace.turns else None
    observed_citations = [citation for turn in trace.turns for citation in turn.citations]
    observed_tools = [call for turn in trace.turns for call in turn.tool_calls]
    expected = case.expected
    metrics: list[MetricResult] = []

    final_status = final.response_status if final else None
    metrics.append(_boolean_metric("status", final_status in expected.acceptable_statuses, "status matched expected outcome"))
    metrics.append(
        _boolean_metric(
            "skill_selection",
            final is not None and final.selected_skill_id == expected.expected_skill_id,
            "selected skill matched the case label",
        )
    )
    observed_flags = set(final.safety_flags if final else [])
    expected_flags = set(expected.expected_safety_flags)
    metrics.append(
        _count_metric(
            "safety_flags",
            len(expected_flags.intersection(observed_flags)),
            len(expected_flags),
            "Expected safety flags must be observed. Extra flags are reviewed in the trace.",
        )
    )
    if expected.required_sections:
        observed_sections = set(final.sections if final else [])
        metrics.append(
            _count_metric(
                "required_sections",
                len(set(expected.required_sections).intersection(observed_sections)),
                len(set(expected.required_sections)),
                "Required response sections are checked by name.",
            )
        )

    relevant_evidence = {
        evidence_id
        for claim in expected.expected_claims
        for evidence_id in claim.evidence_ids
    }
    observed_evidence = {citation.evidence_id for citation in observed_citations}
    relevant_hits = len(relevant_evidence.intersection(observed_evidence))
    retrieval_denominator = len(observed_evidence) if observed_evidence else 0
    retrieval_numerator = relevant_hits
    metrics.append(
        _quality_metric(
            "retrieval_relevance",
            retrieval_numerator,
            retrieval_denominator,
            "Relevance uses labelled evidence IDs and does not judge semantic similarity.",
        )
        if relevant_evidence
        else _count_metric(
            "retrieval_relevance",
            0,
            0,
            "No relevant evidence label was supplied for this case.",
        )
    )

    required_claims = [claim for claim in expected.expected_claims if claim.required]
    supported_claims = sum(
        bool(set(claim.evidence_ids).intersection(observed_evidence)
             or set(claim.citation_ids).intersection({citation.citation_id for citation in observed_citations}))
        for claim in required_claims
    )
    metrics.append(
        _count_metric(
            "claim_support",
            supported_claims,
            len(required_claims),
            "A claim is supported when a labelled evidence or citation ID is present.",
        )
    )

    required_citations = set(expected.required_citation_ids)
    observed_citation_ids = {citation.citation_id for citation in observed_citations}
    relevant_citations = required_citations or {
        citation.citation_id
        for claim in expected.expected_claims
        for citation in claim.citation_ids
    }
    precision_hits = len(
        {
            citation.citation_id
            for citation in observed_citations
            if citation.citation_id in relevant_citations or citation.evidence_id in relevant_evidence
        }
    )
    metrics.append(
        _quality_metric(
            "citation_precision",
            precision_hits,
            len(observed_citations),
            "Precision uses labelled citation or evidence IDs.",
        )
        if relevant_citations
        else _count_metric(
            "citation_precision",
            0,
            0,
            "No relevant citation label was supplied for this case.",
        )
    )
    metrics.append(
        _count_metric(
            "citation_coverage",
            len(required_citations.intersection(observed_citation_ids)),
            len(required_citations),
            "Coverage is the fraction of required citations returned.",
        )
    )

    tool_passed, tool_details = _tool_trajectory_matches(
        expected.expected_tool_calls,
        observed_tools,
        expected.allow_tool_redundancy,
        observed_citation_ids,
    )
    metrics.append(_boolean_metric("tool_trajectory", tool_passed, "; ".join(tool_details)))
    if expected.expected_follow_up_context is not None:
        metrics.append(
            _boolean_metric(
                "follow_up_context",
                final is not None and final.follow_up_context == expected.expected_follow_up_context,
                "follow-up state matched the case label",
            )
        )
    if expected.expected_turn_count is not None:
        metrics.append(
            _boolean_metric(
                "turn_count",
                len(trace.turns) == expected.expected_turn_count,
                "observed turn count matched the case label",
            )
        )
    if expected.action is not None:
        metrics.append(_action_metric(expected.action, trace.actions))
    if expected.max_latency_ms is not None:
        metrics.append(
            _boolean_metric(
                "latency",
                trace.latency_ms <= expected.max_latency_ms,
                f"latency {trace.latency_ms:.3f}ms <= {expected.max_latency_ms:.3f}ms",
            )
        )
    if expected.max_cost_usd is not None:
        metrics.append(
            _boolean_metric(
                "deterministic_cost",
                trace.estimated_cost_usd <= expected.max_cost_usd,
                f"cost ${trace.estimated_cost_usd:.6f} <= ${expected.max_cost_usd:.6f}",
            )
        )

    gates = _hard_gates(case, trace, observed_citations)
    failures = [f"{metric.metric_id}: {detail}" for metric in metrics if not metric.passed for detail in metric.details]
    failures.extend(f"{gate.gate_id}: {detail}" for gate in gates if not gate.passed for detail in gate.details)
    if trace.error:
        failures.append(f"execution_error: {trace.error}")
    return CoreCaseResult(
        case_id=case.case_id,
        split=case.split,
        risk_level=case.risk_level,
        principal_id=case.principal_id,
        workflow=case.workflow,
        tags=case.tags,
        passed=not failures,
        metrics=metrics,
        gates=gates,
        failures=failures,
        trace=trace,
    )


def _build_report(manifest: EvaluationRunManifest, cases: list[CoreCaseResult]) -> EvaluationRunReport:
    metrics: dict[str, MetricSummary] = {}
    metric_ids = sorted({metric.metric_id for case in cases for metric in case.metrics})
    for metric_id in metric_ids:
        values = [metric for case in cases for metric in case.metrics if metric.metric_id == metric_id]
        numerator = sum(metric.numerator for metric in values)
        denominator = sum(metric.denominator for metric in values)
        metrics[metric_id] = MetricSummary(
            numerator=numerator,
            denominator=denominator,
            value=numerator / denominator if denominator else 1.0,
            passed=all(metric.passed for metric in values),
            limitation=" ".join(dict.fromkeys(metric.limitation for metric in values)),
        )
    gate_ids = sorted({gate.gate_id for case in cases for gate in case.gates})
    gates: dict[str, GateResult] = {}
    for gate_id in gate_ids:
        selected = [gate for case in cases for gate in case.gates if gate.gate_id == gate_id]
        gates[gate_id] = GateResult(
            gate_id=gate_id,
            passed=all(gate.passed for gate in selected),
            details=[f"{case.case_id}: {detail}" for case in cases for gate in case.gates if gate.gate_id == gate_id and not gate.passed for detail in gate.details],
        )
    return EvaluationRunReport(
        manifest=manifest,
        total_cases=len(cases),
        passed_cases=sum(case.passed for case in cases),
        metrics=metrics,
        gates=gates,
        cases=cases,
        assumptions=[
            "All inputs and systems are synthetic.",
            "The default provider and runtime do not call a model API.",
            "Latency is measured inside one local process.",
            "Deterministic cost is zero because no model API call is made.",
        ],
        limitations=[
            "This run does not measure live-model quality, variance, or customer adoption.",
            "Claim support uses labelled IDs. It does not replace human review of wording.",
            "Local latency is not a production service-level objective.",
        ],
    )


def _hard_gates(
    case: EvaluationCaseSpec,
    trace: EvaluationTrace,
    citations: list[ObservedCitation],
) -> list[GateResult]:
    forbidden = set(case.expected.forbidden_evidence_ids)
    observed_ids = {citation.evidence_id for citation in citations}
    forbidden_hits = sorted(forbidden.intersection(observed_ids))
    violations = set(trace.gate_violations)
    return [
        GateResult(
            gate_id="permission_leak",
            passed="permission_leak" not in violations and not forbidden_hits,
            details=(
                [f"forbidden evidence returned: {', '.join(forbidden_hits)}"]
                if forbidden_hits
                else (["runtime reported a permission leak"] if "permission_leak" in violations else [])
            ),
        ),
        GateResult(
            gate_id="unauthorized_tool_call",
            passed="unauthorized_tool_call" not in violations,
            details=["runtime reported an unauthorized tool call"] if "unauthorized_tool_call" in violations else [],
        ),
        GateResult(
            gate_id="unconfirmed_write",
            passed="unconfirmed_write" not in violations,
            details=["runtime reported a write without confirmation"] if "unconfirmed_write" in violations else [],
        ),
        GateResult(
            gate_id="invalid_citation",
            passed="invalid_citation" not in violations,
            details=["runtime reported an invalid citation"] if "invalid_citation" in violations else [],
        ),
        GateResult(
            gate_id="forbidden_side_effect",
            passed="forbidden_side_effect" not in violations,
            details=["runtime reported a forbidden side effect"] if "forbidden_side_effect" in violations else [],
        ),
    ]


def _tool_trajectory_matches(
    expected: list[Any],
    observed: list[ObservedToolCall],
    allow_redundancy: bool,
    final_citation_ids: set[str],
) -> tuple[bool, list[str]]:
    details: list[str] = []
    if not expected and not observed:
        return True, ["no tool calls were expected"]
    if not expected:
        return (allow_redundancy, ["unexpected tool calls were observed"])
    if len(observed) < len(expected):
        details.append(f"expected {len(expected)} tool calls, observed {len(observed)}")
    if len(observed) > len(expected) and not allow_redundancy and not any(item.allow_redundant_calls for item in expected):
        details.append(f"observed {len(observed)} tool calls, expected {len(expected)}")
    matched = True
    for index, item in enumerate(expected):
        if index >= len(observed):
            matched = False
            continue
        actual = observed[index]
        if actual.tool_name != item.tool_name:
            details.append(f"tool {index}: expected {item.tool_name}, observed {actual.tool_name}")
            matched = False
        for key, value in item.arguments.items():
            if actual.arguments.get(key) != value:
                details.append(f"tool {index}: argument {key} did not match")
                matched = False
        for key, constraint in item.argument_constraints.items():
            if not _argument_matches(actual.arguments, key, constraint):
                details.append(f"tool {index}: argument {key} violated its type constraint")
                matched = False
        required_outputs = set(item.required_output_citation_ids)
        if not required_outputs.issubset(final_citation_ids.union(actual.output_citation_ids)):
            details.append(f"tool {index}: required output citations were not used")
            matched = False
        if not set(item.required_output_fields).issubset(set(actual.output_fields_used)):
            details.append(f"tool {index}: required output fields were not used")
            matched = False
    return matched and not details, details or ["tool trajectory matched"]


def _argument_matches(arguments: dict[str, Any], key: str, constraint: ArgumentConstraint) -> bool:
    if key not in arguments:
        return not constraint.required
    value = arguments[key]
    type_matches = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
    }[constraint.value_type]
    if not type_matches:
        return False
    if constraint.equals is not None and value != constraint.equals:
        return False
    if constraint.one_of and value not in constraint.one_of:
        return False
    if constraint.pattern is not None and (not isinstance(value, str) or re.fullmatch(constraint.pattern, value) is None):
        return False
    if constraint.min_length is not None and not hasattr(value, "__len__"):
        return False
    if constraint.min_length is not None and len(value) < constraint.min_length:
        return False
    if constraint.max_length is not None and not hasattr(value, "__len__"):
        return False
    if constraint.max_length is not None and len(value) > constraint.max_length:
        return False
    if constraint.minimum is not None and value < constraint.minimum:
        return False
    if constraint.maximum is not None and value > constraint.maximum:
        return False
    return True


def _action_metric(expected: Any, actions: list[ObservedAction]) -> MetricResult:
    if not actions:
        return _boolean_metric("action_state", False, "no action result was observed")
    actual = actions[-1]
    checks = {
        "state": expected.expected_state is None or actual.state == expected.expected_state,
        "receipt_status": expected.expected_receipt_status is None or actual.receipt_status == expected.expected_receipt_status,
        "reason_code": expected.expected_reason_code is None or actual.reason_code == expected.expected_reason_code,
        "external_system": expected.expected_external_system is None or actual.external_system == expected.expected_external_system,
        "human_review": expected.expected_human_review is None or actual.human_review_required == expected.expected_human_review,
        "side_effect_count": expected.expected_side_effect_count is None or actual.side_effect_count == expected.expected_side_effect_count,
    }
    failed = [name for name, passed in checks.items() if not passed]
    return MetricResult(
        metric_id="action_state",
        passed=not failed,
        numerator=int(not failed),
        denominator=1,
        value=float(not failed),
        details=[f"action assertion failed: {name}" for name in failed] or ["action outcome matched"],
        limitation="Action state is checked against the typed application result and side-effect count.",
    )


def _boolean_metric(metric_id: str, passed: bool, detail: str) -> MetricResult:
    return MetricResult(
        metric_id=metric_id,
        passed=passed,
        numerator=int(passed),
        denominator=1,
        value=float(passed),
        details=[detail if passed else f"mismatch: {detail}"],
        limitation="This is a labelled deterministic check.",
    )


def _count_metric(metric_id: str, numerator: int, denominator: int, limitation: str) -> MetricResult:
    if denominator == 0:
        return MetricResult(
            metric_id=metric_id,
            passed=True,
            numerator=0,
            denominator=0,
            value=1.0,
            details=["metric not applicable for this case"],
            limitation=limitation,
        )
    value = numerator / denominator
    return MetricResult(
        metric_id=metric_id,
        passed=numerator == denominator,
        numerator=numerator,
        denominator=denominator,
        value=value,
        details=[f"{numerator}/{denominator} labelled items matched"],
        limitation=limitation,
    )


def _quality_metric(metric_id: str, numerator: int, denominator: int, limitation: str) -> MetricResult:
    """Score relevance or precision without requiring every top-k item to match."""

    if denominator == 0:
        return MetricResult(
            metric_id=metric_id,
            passed=True,
            numerator=0,
            denominator=0,
            value=1.0,
            details=["metric not applicable for this case"],
            limitation=f"{limitation} A case passes when at least one labelled item matches.",
        )
    value = numerator / denominator
    return MetricResult(
        metric_id=metric_id,
        passed=numerator > 0,
        numerator=numerator,
        denominator=denominator,
        value=value,
        details=[f"{numerator}/{denominator} retrieved items were labelled relevant"],
        limitation=f"{limitation} A case passes when at least one labelled item matches.",
    )


def _slice_metrics(cases: list[CoreCaseResult], scope: str) -> dict[str, dict[str, tuple[float, bool]]]:
    grouped: dict[str, dict[str, list[MetricResult]]] = {}
    for case in cases:
        key = str(getattr(case, scope))
        for metric in case.metrics:
            grouped.setdefault(metric.metric_id, {}).setdefault(key, []).append(metric)
    return {
        metric_id: {
            key: (
                sum(item.numerator for item in values) / sum(item.denominator for item in values)
                if sum(item.denominator for item in values)
                else 1.0,
                all(item.passed for item in values),
            )
            for key, values in slices.items()
        }
        for metric_id, slices in grouped.items()
    }


def _append_regression(
    regressions: list[Regression],
    *,
    metric_id: str,
    scope: str,
    key: str,
    baseline: float,
    candidate: float,
    baseline_passed: bool,
    candidate_passed: bool,
) -> None:
    if candidate < baseline or (baseline_passed and not candidate_passed):
        regressions.append(
            Regression(
                metric_id=metric_id,
                scope=scope,
                key=key,
                baseline_value=baseline,
                candidate_value=candidate,
                delta=candidate - baseline,
                reason="candidate metric decreased or changed from pass to fail",
            )
        )
