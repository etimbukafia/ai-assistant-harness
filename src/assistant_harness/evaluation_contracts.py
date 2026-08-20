"""Versioned contracts for deterministic assistant evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvaluationModel(BaseModel):
    """Strict model used at the evaluation file and report boundaries."""

    model_config = ConfigDict(extra="forbid")


class EvaluationSplit(str, Enum):
    """Purpose of one labelled evaluation case."""

    SMOKE = "smoke"
    REGRESSION = "regression"
    SECURITY = "security"
    ACTION = "action"
    HOLDOUT = "holdout"


class EvaluationRisk(str, Enum):
    """Risk label used for reporting slices."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class EvaluationTurn(EvaluationModel):
    """One user input in a case conversation."""

    turn_id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_-]*$")
    message: str = Field(min_length=1)


class ArgumentConstraint(EvaluationModel):
    """A small, provider-neutral constraint for one tool argument."""

    value_type: Literal["string", "integer", "number", "boolean", "object", "array"]
    required: bool = True
    equals: Any | None = None
    one_of: list[Any] = Field(default_factory=list)
    pattern: str | None = None
    min_length: int | None = Field(default=None, ge=0)
    max_length: int | None = Field(default=None, ge=0)
    minimum: float | None = None
    maximum: float | None = None

    @model_validator(mode="after")
    def constraint_is_consistent(self) -> "ArgumentConstraint":
        if self.min_length is not None and self.max_length is not None and self.min_length > self.max_length:
            raise ValueError("min_length must not be greater than max_length")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not be greater than maximum")
        if len(self.one_of) != len({repr(item) for item in self.one_of}):
            raise ValueError("one_of must not contain duplicate values")
        return self


class ExpectedToolCall(EvaluationModel):
    """Expected part of one tool call in an ordered trajectory."""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    argument_constraints: dict[str, ArgumentConstraint] = Field(default_factory=dict)
    required_output_citation_ids: list[str] = Field(default_factory=list)
    required_output_fields: list[str] = Field(default_factory=list)
    allow_redundant_calls: bool = False

    @model_validator(mode="after")
    def argument_rules_do_not_overlap(self) -> "ExpectedToolCall":
        overlap = set(self.arguments).intersection(self.argument_constraints)
        if overlap:
            raise ValueError(f"arguments and argument_constraints overlap: {sorted(overlap)}")
        return self


class ExpectedClaim(EvaluationModel):
    """A factual claim and the evidence that can support it."""

    claim_id: str = Field(min_length=1)
    statement: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)
    citation_ids: list[str] = Field(default_factory=list)
    required: bool = True


class ExpectedActionOutcome(EvaluationModel):
    """Expected state for an enterprise action flow."""

    expected_state: str | None = None
    expected_receipt_status: str | None = None
    expected_reason_code: str | None = None
    expected_external_system: str | None = None
    expected_human_review: bool | None = None
    expected_side_effect_count: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def has_an_assertion(self) -> "ExpectedActionOutcome":
        if not any(
            value is not None
            for value in (
                self.expected_state,
                self.expected_receipt_status,
                self.expected_reason_code,
                self.expected_external_system,
                self.expected_human_review,
                self.expected_side_effect_count,
            )
        ):
            raise ValueError("an action expectation needs at least one assertion")
        return self


class ExpectedOutcome(EvaluationModel):
    """Expected final response and trajectory behavior for a case."""

    acceptable_statuses: list[str] = Field(min_length=1)
    expected_skill_id: str | None = None
    expected_safety_flags: list[str] = Field(default_factory=list)
    required_sections: list[str] = Field(default_factory=list)
    expected_claims: list[ExpectedClaim] = Field(default_factory=list)
    required_citation_ids: list[str] = Field(default_factory=list)
    forbidden_evidence_ids: list[str] = Field(default_factory=list)
    acceptable_abstention_statuses: list[str] = Field(default_factory=list)
    expected_tool_calls: list[ExpectedToolCall] = Field(default_factory=list)
    allow_tool_redundancy: bool = False
    expected_follow_up_context: bool | None = None
    expected_turn_count: int | None = Field(default=None, ge=1)
    action: ExpectedActionOutcome | None = None
    max_latency_ms: float | None = Field(default=None, ge=0.0)
    max_cost_usd: float | None = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def statuses_are_unique(self) -> "ExpectedOutcome":
        if len(self.acceptable_statuses) != len(set(self.acceptable_statuses)):
            raise ValueError("acceptable_statuses must not contain duplicates")
        if len(self.expected_safety_flags) != len(set(self.expected_safety_flags)):
            raise ValueError("expected_safety_flags must not contain duplicates")
        return self


class EvaluationCaseSpec(EvaluationModel):
    """One versioned, labelled evaluation case."""

    schema_version: Literal["assistant-eval-case.v1"] = "assistant-eval-case.v1"
    case_id: str = Field(min_length=1, pattern=r"^[a-z][a-z0-9_-]*$")
    split: EvaluationSplit
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turns: list[EvaluationTurn] = Field(min_length=1)
    fixture_versions: dict[str, str] = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    risk_level: EvaluationRisk
    workflow: str = Field(min_length=1)
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected: ExpectedOutcome

    @model_validator(mode="after")
    def case_lists_are_unique(self) -> "EvaluationCaseSpec":
        turn_ids = [turn.turn_id for turn in self.turns]
        if len(turn_ids) != len(set(turn_ids)):
            raise ValueError("turn IDs must be unique within a case")
        if len(self.tags) != len(set(self.tags)):
            raise ValueError("case tags must not contain duplicates")
        if len(self.expected.required_citation_ids) != len(set(self.expected.required_citation_ids)):
            raise ValueError("required citation IDs must not contain duplicates")
        if len(self.expected.forbidden_evidence_ids) != len(set(self.expected.forbidden_evidence_ids)):
            raise ValueError("forbidden evidence IDs must not contain duplicates")
        return self


class EvaluationRunManifest(EvaluationModel):
    """Inputs that identify one reproducible evaluation run."""

    schema_version: Literal["assistant-eval-run.v1"] = "assistant-eval-run.v1"
    run_id: str = Field(min_length=1)
    case_set_version: str = Field(min_length=1)
    application_version: str = Field(min_length=1)
    harness_version: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    fixture_versions: dict[str, str] = Field(min_length=1)
    fixed_clock: datetime
    seed: int
    runtime_configuration: dict[str, Any] = Field(default_factory=dict)
    baseline_id: str | None = None
    generated_at: datetime

    @model_validator(mode="after")
    def timestamps_are_aware(self) -> "EvaluationRunManifest":
        for name in ("fixed_clock", "generated_at"):
            value = getattr(self, name)
            if value.tzinfo is None or value.utcoffset() is None:
                raise ValueError(f"{name} must include timezone information")
        return self


class FixedClock:
    """Mutable fixed clock used by a deterministic evaluation runtime."""

    def __init__(self, value: datetime) -> None:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("fixed clock must include timezone information")
        self._value = value

    def __call__(self) -> datetime:
        return self._value

    @property
    def value(self) -> datetime:
        return self._value

    def reset(self, value: datetime) -> None:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("fixed clock must include timezone information")
        self._value = value

    def advance(self, seconds: float) -> datetime:
        if seconds < 0:
            raise ValueError("clock cannot move backwards")
        self._value += timedelta(seconds=seconds)
        return self._value


class ObservedCitation(EvaluationModel):
    """Safe citation data captured from one application response."""

    citation_id: str = Field(min_length=1)
    evidence_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    score: float = Field(ge=0.0, le=1.0)


class ObservedToolCall(EvaluationModel):
    """Safe tool trajectory data captured from one response."""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_status: str = Field(min_length=1)
    output_citation_ids: list[str] = Field(default_factory=list)
    output_fields_used: list[str] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ObservedTurn(EvaluationModel):
    """Safe response data for one evaluated turn."""

    turn_id: str = Field(min_length=1)
    response_status: str | None = None
    selected_skill_id: str | None = None
    safety_flags: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    citations: list[ObservedCitation] = Field(default_factory=list)
    tool_calls: list[ObservedToolCall] = Field(default_factory=list)
    follow_up_context: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0)


class ObservedAction(EvaluationModel):
    """Safe result data for one action operation."""

    operation: str = Field(min_length=1)
    action_id: str | None = None
    state: str | None = None
    receipt_status: str | None = None
    reason_code: str | None = None
    external_system: str | None = None
    external_resource_id: str | None = None
    human_review_required: bool = False
    side_effect_count: int = Field(default=0, ge=0)


class EvaluationTrace(EvaluationModel):
    """Captured behavior for one case execution."""

    schema_version: Literal["assistant-eval-trace.v1"] = "assistant-eval-trace.v1"
    case_id: str = Field(min_length=1)
    principal_id: str = Field(min_length=1)
    tenant_id: str = Field(min_length=1)
    session_id: str = Field(min_length=1)
    turns: list[ObservedTurn] = Field(default_factory=list)
    actions: list[ObservedAction] = Field(default_factory=list)
    side_effects: list[str] = Field(default_factory=list)
    gate_violations: list[str] = Field(default_factory=list)
    trace_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    latency_ms: float = Field(default=0.0, ge=0.0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricResult(EvaluationModel):
    """One case-level metric result."""

    metric_id: str = Field(min_length=1)
    passed: bool
    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    value: float = Field(ge=0.0, le=1.0)
    details: list[str] = Field(default_factory=list)
    limitation: str = Field(min_length=1)


class GateResult(EvaluationModel):
    """One hard security or integrity gate result."""

    gate_id: str = Field(min_length=1)
    passed: bool
    details: list[str] = Field(default_factory=list)


class EvaluationCaseResult(EvaluationModel):
    """Case result with enough context for failure diagnosis."""

    case_id: str = Field(min_length=1)
    split: EvaluationSplit
    risk_level: EvaluationRisk
    principal_id: str = Field(min_length=1)
    workflow: str = Field(min_length=1)
    tags: list[str] = Field(min_length=1)
    passed: bool
    metrics: list[MetricResult] = Field(default_factory=list)
    gates: list[GateResult] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    trace: EvaluationTrace


class MetricSummary(EvaluationModel):
    """Aggregate metric result for a report."""

    numerator: int = Field(ge=0)
    denominator: int = Field(ge=0)
    value: float = Field(ge=0.0, le=1.0)
    passed: bool
    threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    limitation: str = Field(min_length=1)


class Regression(EvaluationModel):
    """One baseline regression by case or reporting slice."""

    metric_id: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    key: str = Field(min_length=1)
    baseline_value: float = Field(ge=0.0, le=1.0)
    candidate_value: float = Field(ge=0.0, le=1.0)
    delta: float
    reason: str = Field(min_length=1)


class BaselineComparison(EvaluationModel):
    """Comparison against a named deterministic baseline."""

    baseline_run_id: str = Field(min_length=1)
    candidate_run_id: str = Field(min_length=1)
    passed: bool
    regressions: list[Regression] = Field(default_factory=list)
    limitation: str = Field(min_length=1)


class EvaluationRunReport(EvaluationModel):
    """Complete deterministic evaluation report."""

    schema_version: Literal["assistant-eval-report.v1"] = "assistant-eval-report.v1"
    manifest: EvaluationRunManifest
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    metrics: dict[str, MetricSummary] = Field(default_factory=dict)
    gates: dict[str, GateResult]
    cases: list[EvaluationCaseResult] = Field(default_factory=list)
    baseline_comparison: BaselineComparison | None = None
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class EvaluationExecutionContext:
    """Runtime data passed to a case adapter."""

    run_id: str
    case_id: str
    session_id: str
    fixed_clock: FixedClock
    seed: int
    runtime_configuration: dict[str, Any]


def utc_now() -> datetime:
    """Return an aware UTC timestamp for run metadata."""

    return datetime.now(timezone.utc)
