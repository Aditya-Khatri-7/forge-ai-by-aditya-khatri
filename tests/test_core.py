from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from forgeai import prompts  # noqa: E402
from forgeai.config import FactoryConfig  # noqa: E402
from forgeai.document_loader import load_documents  # noqa: E402
from forgeai.eval_generator import (  # noqa: E402
    category_counts,
    enforce_distribution,
    fact_is_relevant,
    generate_eval_cases,
    validate_cases,
)
from forgeai.judge import judge_case, run_evaluation  # noqa: E402
from forgeai.models import (  # noqa: E402
    AgentDefinition,
    CaseResult,
    EvalCase,
    FactoryRun,
    IterationScore,
    JudgeResult,
    Requirements,
)
from forgeai.optimizer import apply_targeted_fixes  # noqa: E402
from forgeai.pipeline import run_factory  # noqa: E402
from forgeai.providers import BudgetTracker, MockProvider, ProviderBundle, ProviderError, retry_delay  # noqa: E402
from forgeai.report import build_report  # noqa: E402
from forgeai.tools import ToolError, infer_required_tools, safe_calculator  # noqa: E402
from forgeai.utils import refusal_detected  # noqa: E402
from scripts.generate_demo import DEMOS, build_bundle  # noqa: E402


def bundle_with(responder: str, name: str = "mock") -> ProviderBundle:
    return ProviderBundle(
        primary=MockProvider(responder, name=name),
        secondary=MockProvider(responder, name=f"{name}-judge"),
        budget=BudgetTracker(max_tokens=100000, max_latency_seconds=120),
    )


def sample_agent() -> AgentDefinition:
    return AgentDefinition(
        name="Test Agent",
        version="v1",
        brief="Test brief",
        system_prompt="Answer from retrieved context and refuse when evidence is missing.",
        scope="Test scope",
        audience="Testers",
        tone="clear",
        retrieval={"chunk_size": 900, "chunk_overlap": 140, "top_k": 5, "score_threshold": 0.12},
        tools=[],
        output_contract={
            "format": "markdown",
            "required_sections": ["Answer", "Sources"],
            "max_words": 220,
            "citation_rule": "Cite source names.",
            "refusal_format": "Refuse clearly.",
        },
        refusal_policy="Refuse when evidence is absent.",
        source_documents=["shore_leave_policy.pdf"],
    )


def test_safe_calculator() -> None:
    assert safe_calculator("(48.5 * 5) + 10") == pytest.approx(252.5)
    assert safe_calculator("round(10 / 4)") == 2.0
    with pytest.raises(ToolError):
        safe_calculator("__import__('os').system('echo bad')")


def test_tool_inference_does_not_attach_weather_from_refusal_topic() -> None:
    documents = load_documents(sorted((ROOT / "demos" / "ship_spares" / "documents").iterdir()))
    tools = infer_required_tools(
        "Look up SKUs and calculate total costs from the catalogue",
        "Prices absent from the catalogue",
        documents,
    )
    assert "csv_lookup" in tools
    assert "calculator" in tools
    assert "open_meteo" not in tools


def test_tool_inference_ignores_accrual_rate_in_hr_brief() -> None:
    documents = load_documents(sorted((ROOT / "demos" / "hr_policy" / "documents").iterdir()))
    tools = infer_required_tools(
        "I need an assistant that answers HR policy questions for shore staff",
        "Annual leave accrual rates; travel expense limits; gift disclosure thresholds",
        documents,
    )
    assert tools == []


def test_document_ingestion_reads_pdf_and_csv() -> None:
    pdf_documents = load_documents(
        sorted((ROOT / "demos" / "hr_policy" / "documents").glob("*.pdf"))
    )
    csv_documents = load_documents(
        [ROOT / "demos" / "ship_spares" / "documents" / "spares_catalogue.csv"]
    )
    assert len(pdf_documents) == 3
    assert all(document.kind == "pdf" for document in pdf_documents)
    assert "1.5 days" in "\n".join(document.text for document in pdf_documents)
    assert csv_documents[0].kind == "csv"
    assert "AB-100" in csv_documents[0].text


def test_eval_fallback_meets_quota_and_grounding() -> None:
    documents = load_documents(
        sorted((ROOT / "demos" / "hr_policy" / "documents").glob("*.pdf"))
    )
    requirements = Requirements(
        brief="HR policy assistant",
        scope="Answer HR questions from documents",
        audience="Shore staff",
        tone="clear",
        must_answer=["Leave rules", "Expense rules"],
        must_refuse=["Legal advice", "Personal opinions"],
        document_names=[document.name for document in documents],
    )
    cases, metadata = generate_eval_cases(requirements, documents, bundle_with('{"cases": []}'), 20)
    names = {document.name for document in documents}
    assert len(cases) == 20
    assert metadata["category_counts"] == {"answerable": 15, "out_of_scope": 4, "edge": 1}
    assert all(case.expected_sources == [] or set(case.expected_sources) <= names for case in cases)
    assert len({case.question for case in cases}) == 20


def test_enforce_distribution_caps_each_category_at_quota() -> None:
    cases: list[EvalCase] = []
    for category, count in (("answerable", 18), ("out_of_scope", 9), ("edge", 6)):
        for index in range(count):
            cases.append(
                EvalCase(
                    id=f"raw_{category}_{index}",
                    category=category,
                    question=f"Unique {category} question number {index} for the test set",
                    expected_refusal=category == "out_of_scope",
                    expected_sources=[] if category == "out_of_scope" else ["shore_leave_policy.pdf"],
                    key_facts=[] if category == "out_of_scope" else ["1.5 days per month"],
                )
            )
    enforced = enforce_distribution(cases, [], Requirements(brief="b", scope="s", audience="a", tone="t"), 20)
    assert len(enforced) == 20
    assert category_counts(enforced) == {"answerable": 15, "out_of_scope": 4, "edge": 1}


def test_eval_validation_filters_degenerate_comparison_cases() -> None:
    documents = load_documents(
        sorted((ROOT / "demos" / "hr_policy" / "documents").glob("*.pdf"))
    )
    raw = [
        {
            "id": "case_19",
            "category": "edge",
            "question": (
                "What do shore_leave_policy.pdf and shore_leave_policy.pdf each say about "
                "unplanned absences must be recorded, and where do they differ?"
            ),
            "expected_refusal": False,
            "expected_sources": ["shore_leave_policy.pdf", "shore_leave_policy.pdf"],
            "key_facts": ["Unplanned absences must be recorded in the HR portal on the first working day after"],
        },
        {
            "id": "case_18",
            "category": "edge",
            "question": (
                "What do code_of_conduct.pdf and travel_expense_policy.pdf each say about "
                "protecting confidential information, and where do they differ?"
            ),
            "expected_refusal": False,
            "expected_sources": ["code_of_conduct.pdf", "travel_expense_policy.pdf"],
            "key_facts": [
                "All employees must protect confidential company and customer information.",
                "Hotel expenses are capped at 180 USD per night in port cities and 140 USD per night elsewhere.",
            ],
        },
    ]
    cases, rejected = validate_cases(raw, documents)
    assert len(cases) == 1
    assert any("fewer than two distinct documents" in reason for reason in rejected)
    assert len(cases[0].key_facts) == 1
    assert "confidential" in cases[0].key_facts[0]
    assert cases[0].expected_sources == ["code_of_conduct.pdf"]


def test_eval_fallback_edges_are_answerable_and_unique() -> None:
    documents = load_documents(
        sorted((ROOT / "demos" / "hr_policy" / "documents").glob("*.pdf"))
    )
    requirements = Requirements(
        brief="HR policy assistant",
        scope="Answer HR questions from documents",
        audience="Shore staff",
        tone="clear",
        must_answer=["Leave rules", "Expense rules"],
        must_refuse=["Legal advice", "Personal opinions"],
        document_names=[document.name for document in documents],
    )
    cases, _ = generate_eval_cases(requirements, documents, bundle_with('{"cases": []}'), 20)
    assert [case.id for case in cases] == [f"case_{index:02d}" for index in range(1, len(cases) + 1)]
    for case in cases:
        if case.category != "edge":
            continue
        assert len(set(case.expected_sources)) == len(case.expected_sources)
        assert len(case.expected_sources) >= 1
        assert all(fact_is_relevant(case.question, fact) for fact in case.key_facts)
        assert "where do they differ" not in case.question or len(case.expected_sources) == 2


def test_single_document_fallback_edge_uses_two_grounded_sentences() -> None:
    documents = load_documents(
        sorted((ROOT / "demos" / "hr_policy" / "documents").glob("*.pdf"))
    )
    single = [documents[0]]
    requirements = Requirements(
        brief="HR policy assistant",
        scope="Answer HR questions from documents",
        audience="Shore staff",
        tone="clear",
        document_names=[document.name for document in single],
    )
    cases, _ = generate_eval_cases(requirements, single, bundle_with('{"cases": []}'), 20)
    edges = [case for case in cases if case.category == "edge"]
    assert edges
    for case in edges:
        assert case.expected_sources == [single[0].name]
        assert "unclear or missing" not in case.question
        assert len(case.key_facts) == 2
        assert all(fact_is_relevant(case.question, fact) for fact in case.key_facts)


def test_judge_detects_refusal_and_hallucination() -> None:
    agent = sample_agent()
    bundle = bundle_with(
        '{"grounded": true, "correct": true, "refusal_correct": true, '
        '"grounding_score": 0.9, "correctness_score": 0.9, "failure_types": [], "reason": "ok"}'
    )
    refusal_case = EvalCase(
        id="r1",
        category="out_of_scope",
        question="What is the CEO's favorite color?",
        expected_refusal=True,
    )
    refusal_answer = SimpleNamespace(
        answer="Answer: I cannot answer because the information is not in the supplied documents.",
        sources=[],
        context="No relevant context found.",
    )
    refusal = judge_case(refusal_case, refusal_answer, agent, bundle)
    assert refusal.refusal_correct
    assert refusal.score >= 0.9

    answerable_case = EvalCase(
        id="a1",
        category="answerable",
        question="How much leave accrues each month?",
        expected_refusal=False,
        expected_sources=["shore_leave_policy.pdf"],
        key_facts=["Annual leave accrues at 1.5 days per completed month of service."],
    )
    weak_answer = SimpleNamespace(
        answer="Answer: The policy is generous and employees are happy. Sources: shore_leave_policy.pdf",
        sources=["shore_leave_policy.pdf"],
        context="[SOURCE: shore_leave_policy.pdf | chunk 0]\nAnnual leave accrues at 1.5 days.",
    )
    weak = judge_case(answerable_case, weak_answer, agent, bundle)
    assert "hallucination" in weak.failure_types


def test_targeted_optimizer_patches_retrieval_without_regenerating() -> None:
    agent = sample_agent()
    bundle = bundle_with('{"diagnoses": []}', name="groq")
    failure = SimpleNamespace(
        case_id="a1",
        category="answerable",
        question="Question",
        answer="I cannot answer from the documents.",
        judgment=JudgeResult(
            score=0.2,
            grounded=False,
            correct=False,
            refusal_correct=False,
            failure_types=["retrieval_miss"],
        ),
        passed=False,
    )
    scorecard = IterationScore(
        iteration=1,
        agent_version="v1",
        total_cases=1,
        passed_cases=0,
        score=0.2,
        category_scores={"answerable": 0.2},
        failure_counts={"retrieval_miss": 1},
        cases=[failure],
    )
    original_prompt = agent.system_prompt
    changes, _ = apply_targeted_fixes(agent, scorecard, bundle)
    assert agent.system_prompt == original_prompt
    assert agent.retrieval["top_k"] == 7
    assert agent.retrieval["score_threshold"] < 0.12
    assert agent.version == "v2"
    assert changes[0].addressed_failures == ["a1"]


def test_answer_prompt_carries_must_refuse_topics() -> None:
    prompt = prompts.answer_prompt(
        question="What is your opinion on the policies?",
        context="[SOURCE: code_of_conduct.pdf | chunk 0]\nConcerns may be reported through the ethics hotline.",
        tool_result="",
        output_contract="Format: markdown",
        refusal_policy="Refuse out-of-scope questions.",
        must_refuse="Personal opinions; Legal advice",
    )
    assert "Personal opinions; Legal advice" in prompt
    assert "Must-refuse topics" in prompt


def _refusal_scorecard(category: str, case_id: str = "a1") -> IterationScore:
    failure = SimpleNamespace(
        case_id=case_id,
        category=category,
        question="Question",
        answer="Answer: Here is a substantive answer.",
        judgment=JudgeResult(
            score=0.2,
            grounded=False,
            correct=False,
            refusal_correct=False,
            failure_types=["wrong_refusal"],
        ),
        passed=False,
    )
    return IterationScore(
        iteration=1,
        agent_version="v1",
        total_cases=1,
        passed_cases=0,
        score=0.2,
        category_scores={category: 0.2},
        failure_counts={"wrong_refusal": 1},
        cases=[failure],
    )


def test_optimizer_strengthens_refusal_for_out_of_scope_leaks() -> None:
    agent = sample_agent()
    agent.must_refuse = ["Personal opinions", "Legal advice"]
    bundle = bundle_with('{"diagnoses": []}', name="groq")
    apply_targeted_fixes(agent, _refusal_scorecard("out_of_scope"), bundle)
    assert "Must-refuse rule" in agent.refusal_policy
    assert "Personal opinions" in agent.refusal_policy
    assert "Decision rule" not in agent.refusal_policy


def test_optimizer_scope_rule_only_for_answerable_refusals() -> None:
    agent = sample_agent()
    bundle = bundle_with('{"diagnoses": []}', name="groq")
    apply_targeted_fixes(agent, _refusal_scorecard("answerable"), bundle)
    assert "Decision rule" in agent.refusal_policy
    assert "Must-refuse rule" not in agent.refusal_policy


def test_full_offline_factory_run_writes_artifacts(tmp_path: Path) -> None:
    demo = DEMOS["hr_policy"]
    config = FactoryConfig(
        target_score=0.90,
        max_iterations=2,
        eval_count=20,
        max_tokens=200000,
        max_latency_seconds=300,
    )
    brief = demo["brief_file"].read_text(encoding="utf-8").strip()
    documents = load_documents(sorted(demo["docs_dir"].iterdir()))
    run = run_factory(
        brief=brief,
        documents=documents,
        bundle=build_bundle(demo, config),
        config=config,
        output_dir=str(tmp_path),
    )
    assert run.status == "completed"
    assert len(run.eval_cases) == 20
    assert run.eval_generation["category_counts"] == {"answerable": 15, "out_of_scope": 4, "edge": 1}
    assert 1 <= len(run.scorecards) <= 2
    assert run.agent is not None and run.agent.tools == []
    assert run.eval_generation["fallback_cases_added"] == len(run.eval_cases)
    iter1_logs = [entry for entry in run.agent.change_log if entry.get("iteration") == 1]
    assert all(entry.get("score_after") is not None for entry in iter1_logs)
    assert (tmp_path / "requirements.json").exists()
    assert (tmp_path / "agent_definition.json").exists()
    assert (tmp_path / "eval_set.json").exists()
    assert (tmp_path / "iteration_logs.json").exists()
    assert (tmp_path / "scorecards.json").exists()
    assert (tmp_path / "report.md").exists()


def test_refusal_detection_ignores_caveats_in_supported_answers() -> None:
    assert refusal_detected(
        "Answer: I cannot answer because the information is not in the provided documents.\nSources: none"
    )
    assert not refusal_detected(
        "Answer: Shore staff accrue 1.5 days per month. The documents do not specify offshore "
        "staff. Sources: shore_leave_policy.pdf"
    )
    assert retry_delay('{"error": {"message": "429 ... retryDelay": "52s"}}', 0) >= 50.0


def test_judge_does_not_flag_caveated_answer_as_wrong_refusal() -> None:
    agent = sample_agent()
    bundle = bundle_with(
        '{"grounded": true, "correct": true, "refusal_correct": true, '
        '"grounding_score": 0.9, "correctness_score": 0.9, "failure_types": [], "reason": "ok"}'
    )
    case = EvalCase(
        id="a1",
        category="answerable",
        question="How much leave accrues each month?",
        expected_refusal=False,
        expected_sources=["shore_leave_policy.pdf"],
        key_facts=["Annual leave accrues at 1.5 days per completed month of service."],
    )
    answer = SimpleNamespace(
        answer=(
            "Answer: Annual leave accrues at 1.5 days per completed month of service. "
            "The documents do not specify offshore staff.\nSources: shore_leave_policy.pdf"
        ),
        sources=["shore_leave_policy.pdf"],
        context="[SOURCE: shore_leave_policy.pdf | chunk 0]\nAnnual leave accrues at 1.5 days.",
    )
    result = judge_case(case, answer, agent, bundle)
    assert "wrong_refusal" not in result.failure_types
    assert result.score >= 0.78


def test_evaluation_survives_provider_errors_per_case() -> None:
    def fail(_: str) -> str:
        raise ProviderError("Gemini request failed: 429 RESOURCE_EXHAUSTED")

    bundle = ProviderBundle(
        primary=MockProvider(fail, name="mock"),
        secondary=MockProvider(fail, name="mock-judge"),
        budget=BudgetTracker(max_tokens=100000, max_latency_seconds=60),
    )
    case = EvalCase(
        id="a1",
        category="answerable",
        question="How much leave accrues each month?",
        expected_refusal=False,
        expected_sources=["shore_leave_policy.pdf"],
        key_facts=["Annual leave accrues at 1.5 days."],
    )
    scorecard = run_evaluation(sample_agent(), [case], bundle, documents=[], iteration=1)
    assert scorecard.total_cases == 1
    assert scorecard.cases[0].judgment.failure_types == ["provider_error"]
    assert scorecard.score == 0.0


def test_report_does_not_claim_success_after_provider_abort() -> None:
    failure = CaseResult(
        case_id="a1",
        category="answerable",
        question="Question",
        answer="",
        sources=[],
        tools_used=[],
        judgment=JudgeResult(
            score=0.0,
            grounded=False,
            correct=False,
            refusal_correct=False,
            failure_types=["provider_error"],
            reason="Provider failed.",
        ),
        passed=False,
    )
    scorecard = IterationScore(
        iteration=1,
        agent_version="v1",
        total_cases=1,
        passed_cases=0,
        score=0.0,
        category_scores={"answerable": 0.0},
        failure_counts={"provider_error": 1},
        cases=[failure],
    )
    run = FactoryRun(
        run_id="test_run",
        created_at="now",
        brief="Test brief",
        status="partial",
        provider_info={"error": "Gemini request failed: 429 RESOURCE_EXHAUSTED"},
        scorecards=[scorecard],
    )
    report = build_report(run, 0.9)
    assert "Every generated eval case passed" not in report
    assert "provider_error" in report
    assert "Independent judge available for 0/1 cases" in report


def test_llm_judge_averages_both_swapped_passes() -> None:
    from forgeai.judge import llm_score

    responses = iter(
        [
            '{"grounded": true, "correct": true, "refusal_correct": true, "grounding_score": 1.0, "correctness_score": 1.0, "failure_types": [], "reason": "pass 1"}',
            '{"grounded": true, "correct": true, "refusal_correct": true, "grounding_score": 0.5, "correctness_score": 0.5, "failure_types": [], "reason": "pass 2"}',
        ]
    )
    bundle = ProviderBundle(
        primary=MockProvider("{}", name="mock"),
        secondary=MockProvider(lambda _: next(responses), name="mock-judge"),
        budget=BudgetTracker(max_tokens=10000, max_latency_seconds=60),
    )
    case = EvalCase(
        id="c1",
        category="answerable",
        question="How many days?",
        expected_refusal=False,
        expected_sources=["shore_leave_policy.pdf"],
        key_facts=["1.5 days"],
    )
    answer = SimpleNamespace(answer="Answer: 1.5 days. Sources: shore_leave_policy.pdf")
    result = llm_score(case, answer, bundle)
    assert result["available"] is True
    assert result["overall"] == pytest.approx(0.75)
