"""Shared Pydantic schemas and enums for autoagent."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    BLOCKED = "blocked"
    DONE = "done"
    DONE_UNVERIFIED = "done_unverified"
    FAILED = "failed"
    CANCELLED = "cancelled"


class StepStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"


class ToolCall(BaseModel):
    id: str = ""
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ModelResponse(BaseModel):
    model: str
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    latency_ms: float = 0.0
    load_duration_ms: float = 0.0
    raw: dict[str, Any] = Field(default_factory=dict)


class PlanStep(BaseModel):
    id: int = Field(..., ge=1)
    description: str
    expected_output: str = ""
    tools_hint: list[str] = Field(default_factory=list)


class RunnableCheck(BaseModel):
    criterion: str
    command: str
    expected_exit_code: int = 0
    expected_output_contains: list[str] = Field(default_factory=list)


class Plan(BaseModel):
    goal: str
    success_criteria: list[str] = Field(..., min_length=1)
    steps: list[PlanStep] = Field(..., min_length=1)
    runnable_checks: list[RunnableCheck] = Field(default_factory=list)


class CriterionCheck(BaseModel):
    criterion: str
    passed: bool
    evidence: str = ""
    status: Literal["passed", "failed", "unverified"] | None = None

    @property
    def effective_status(self) -> str:
        if self.status is not None:
            return self.status
        return "passed" if self.passed else "failed"


class RunnableCheckResult(BaseModel):
    criterion: str
    command: str
    passed: bool
    exit_code: int | None = None
    output_preview: str = ""
    failure_reason: str = ""
    unverified: bool = False
    ungrounded_values: list[str] = Field(default_factory=list)


class ClaimEntailmentItem(BaseModel):
    index: int
    supported: bool
    reason: str = ""


class ClaimEntailmentResult(BaseModel):
    results: list[ClaimEntailmentItem] = Field(default_factory=list)


class VerificationResult(BaseModel):
    passed: bool
    summary: str
    unverified: bool = False
    criteria_results: list[CriterionCheck] = Field(default_factory=list)
    check_results: list[RunnableCheckResult] = Field(default_factory=list)
    missing_or_failed: list[str] = Field(default_factory=list)
    flagged_claims: list[str] = Field(default_factory=list)
    suggested_fix: str = ""


class ToolResult(BaseModel):
    tool_name: str
    success: bool
    output: str = ""
    error: str = ""
    files_changed: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskRecord(BaseModel):
    id: str
    prompt: str
    status: TaskStatus = TaskStatus.PENDING
    result: str = ""
    error: str = ""
    retries: int = 0
    replan_count: int = 0
    steps_taken: int = 0
    tokens_used: int = 0
    elapsed_seconds: float = 0.0
    plan_json: str = ""
    current_step_index: int = 0
    checkpoint_json: str = ""
    report_path: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    started_at: str | None = None
    finished_at: str | None = None


class StepRecord(BaseModel):
    id: int | None = None
    task_id: str
    step_index: int
    description: str
    status: StepStatus = StepStatus.PENDING
    result: str = ""
    error: str = ""
    tool_calls_json: str = "[]"
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)


class ApprovalRecord(BaseModel):
    id: str
    task_id: str
    action_type: str
    action_detail: str
    reason: str
    status: ApprovalStatus = ApprovalStatus.PENDING
    decided_by: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
    decided_at: str | None = None
