from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _jsonable(value: Any) -> Any:
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


class JsonModel:
    def to_dict(self) -> dict[str, Any]:
        return {key: _jsonable(value) for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JsonModel":
        return cls(**payload)


@dataclass
class Document:
    name: str
    text: str
    kind: str = "text"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "metadata": self.metadata,
            "characters": len(self.text),
        }


@dataclass
class Chunk:
    doc_name: str
    chunk_id: str
    text: str
    start: int
    end: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class GroundabilityFinding(JsonModel):
    topic: str
    status: str
    evidence: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class GroundabilityReport(JsonModel):
    supported: list[GroundabilityFinding] = field(default_factory=list)
    unsupported: list[GroundabilityFinding] = field(default_factory=list)
    blocking: bool = False
    recommendation: str = ""
    method: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "GroundabilityReport":
        data = dict(payload)
        data["supported"] = [
            GroundabilityFinding.from_dict(item) if isinstance(item, dict) else item
            for item in data.get("supported", [])
        ]
        data["unsupported"] = [
            GroundabilityFinding.from_dict(item) if isinstance(item, dict) else item
            for item in data.get("unsupported", [])
        ]
        return cls(**data)


@dataclass
class Requirements(JsonModel):
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer: list[str] = field(default_factory=list)
    must_refuse: list[str] = field(default_factory=list)
    clarifying_questions: list[str] = field(default_factory=list)
    clarifications: dict[str, str] = field(default_factory=dict)
    document_names: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    inferred_tools: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Requirements":
        return cls(**payload)


@dataclass
class AgentDefinition(JsonModel):
    name: str
    version: str
    brief: str
    system_prompt: str
    scope: str
    audience: str
    tone: str
    retrieval: dict[str, Any]
    tools: list[str]
    output_contract: dict[str, Any]
    refusal_policy: str
    must_answer: list[str] = field(default_factory=list)
    must_refuse: list[str] = field(default_factory=list)
    source_documents: list[str] = field(default_factory=list)
    change_log: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "AgentDefinition":
        data = dict(payload)
        data.setdefault("change_log", [])
        return cls(**data)


@dataclass
class EvalCase(JsonModel):
    id: str
    category: str
    question: str
    expected_refusal: bool
    expected_sources: list[str] = field(default_factory=list)
    key_facts: list[str] = field(default_factory=list)
    rationale: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EvalCase":
        data = dict(payload)
        data["expected_refusal"] = bool(data.get("expected_refusal", False))
        return cls(**data)


@dataclass
class JudgeResult(JsonModel):
    score: float
    grounded: bool
    correct: bool
    refusal_correct: bool
    failure_types: list[str] = field(default_factory=list)
    deterministic: dict[str, Any] = field(default_factory=dict)
    llm: dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "JudgeResult":
        return cls(**payload)


@dataclass
class CaseResult(JsonModel):
    case_id: str
    category: str
    question: str
    answer: str
    sources: list[str]
    tools_used: list[str]
    judgment: JudgeResult
    passed: bool

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CaseResult":
        data = dict(payload)
        data["judgment"] = JudgeResult.from_dict(data["judgment"])
        return cls(**data)


@dataclass
class IterationScore(JsonModel):
    iteration: int
    agent_version: str
    total_cases: int
    passed_cases: int
    score: float
    category_scores: dict[str, float]
    failure_counts: dict[str, int]
    stopped_reason: str = ""
    cases: list[CaseResult] = field(default_factory=list)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "IterationScore":
        data = dict(payload)
        data["cases"] = [CaseResult.from_dict(item) for item in data.get("cases", [])]
        return cls(**data)


@dataclass
class ChangeRecord(JsonModel):
    iteration: int
    component: str
    change: str
    why: str
    addressed_failures: list[str]
    score_before: float
    score_after: float | None = None

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ChangeRecord":
        return cls(**payload)


@dataclass
class BudgetUsage(JsonModel):
    tokens_estimated: int = 0
    calls: int = 0
    latency_seconds: float = 0.0
    stopped_early: bool = False
    stop_reason: str = ""

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "BudgetUsage":
        return cls(**payload)


@dataclass
class FactoryRun(JsonModel):
    run_id: str
    created_at: str
    brief: str
    status: str
    requirements: Requirements | None = None
    groundability: GroundabilityReport | None = None
    agent: AgentDefinition | None = None
    eval_cases: list[EvalCase] = field(default_factory=list)
    eval_generation: dict[str, Any] = field(default_factory=dict)
    scorecards: list[IterationScore] = field(default_factory=list)
    changes: list[ChangeRecord] = field(default_factory=list)
    budget: BudgetUsage = field(default_factory=BudgetUsage)
    report_markdown: str = ""
    remaining_failures: list[dict[str, Any]] = field(default_factory=list)
    provider_info: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "FactoryRun":
        data = dict(payload)
        for key, model in (
            ("requirements", Requirements),
            ("agent", AgentDefinition),
            ("groundability", GroundabilityReport),
            ("budget", BudgetUsage),
        ):
            value = data.get(key)
            data[key] = model.from_dict(value) if isinstance(value, dict) else None
        data["eval_cases"] = [EvalCase.from_dict(item) for item in data.get("eval_cases", [])]
        data["scorecards"] = [
            IterationScore.from_dict(item) for item in data.get("scorecards", [])
        ]
        data["changes"] = [ChangeRecord.from_dict(item) for item in data.get("changes", [])]
        return cls(**data)
