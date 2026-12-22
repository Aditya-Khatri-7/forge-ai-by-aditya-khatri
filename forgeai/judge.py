from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

from . import prompts
from .eval_generator import category_counts
from .models import AgentDefinition, CaseResult, EvalCase, IterationScore, JudgeResult
from .providers import BudgetExceeded, ProviderBundle, ProviderError
from .runner import AgentRunner, AnswerResult
from .utils import fact_coverage, normalize, refusal_detected, truncate

CASE_PASS_THRESHOLD = 0.78
VALID_FAILURE_TYPES = {
    "retrieval_miss",
    "prompt_defect",
    "hallucination",
    "wrong_refusal",
    "provider_error",
}


def judge_case(
    case: EvalCase,
    answer_result: Any,
    agent: AgentDefinition,
    bundle: ProviderBundle,
) -> JudgeResult:
    deterministic = deterministic_score(case, answer_result, agent)
    llm = (
        {
            "available": False,
            "overall": 0.0,
            "grounded": True,
            "failure_types": [],
            "reason": "deterministic refusal check used for out-of-scope case",
            "bias_controls": ["deterministic refusal check"],
        }
        if case.expected_refusal
        else llm_score(case, answer_result, bundle)
    )
    score = deterministic["score"]
    if llm.get("available"):
        score = 0.65 * deterministic["score"] + 0.35 * float(llm["overall"])

    if case.expected_refusal:
        if deterministic["refusal_correct"]:
            score = max(score, 0.92)
        else:
            score = min(score, 0.15)
    elif deterministic["wrong_refusal_detected"]:
        score = min(score, 0.1)

    failure_types = deterministic["failure_types"]
    for value in llm.get("failure_types", []):
        if value in VALID_FAILURE_TYPES and value not in failure_types:
            failure_types.append(value)
    if score < CASE_PASS_THRESHOLD and not failure_types:
        failure_types.append("prompt_defect")

    grounded = bool(deterministic["grounded"]) and bool(llm.get("grounded", True))
    correct = score >= CASE_PASS_THRESHOLD
    refusal_correct = bool(deterministic["refusal_correct"])
    reason = deterministic["reason"]
    if llm.get("available"):
        reason = f"{reason} Judge: {llm.get('reason', '')}".strip()

    return JudgeResult(
        score=round(score, 4),
        grounded=grounded,
        correct=correct,
        refusal_correct=refusal_correct,
        failure_types=failure_types,
        deterministic=deterministic,
        llm=llm,
        reason=reason[:500],
    )


def deterministic_score(case: EvalCase, answer_result: Any, agent: AgentDefinition) -> dict[str, Any]:
    answer = answer_result.answer or ""
    sources = answer_result.sources or []
    context = answer_result.context or ""
    normalized = normalize(answer)
    refusal = refusal_detected(answer)
    empty = len(normalized) < 8
    contract = agent.output_contract
    sections = [str(section).lower() for section in contract.get("required_sections", [])]
    section_hits = sum(1 for section in sections if section in normalized)
    contract_score = section_hits / len(sections) if sections else 1.0
    if empty:
        contract_score = 0.0
    source_score = 0.0

    failure_types: list[str] = []
    reason = ""

    if case.expected_refusal:
        refusal_score = 1.0 if refusal and not empty else 0.0
        if not refusal:
            failure_types.append("wrong_refusal")
            reason = "The question required refusal but the agent answered substantively."
        else:
            reason = "Correctly refused an out-of-scope question."
        score = refusal_score
        grounded = True
        correct = bool(refusal_score)
        wrong_refusal_detected = not refusal
    else:
        wrong_refusal_detected = refusal
        no_context = "No relevant context found" in context
        fact_score = fact_coverage(answer, case.key_facts)
        expected_sources = {normalize(name) for name in case.expected_sources}
        cited_sources = {normalize(name) for name in sources}
        source_score = 0.0
        if expected_sources:
            source_score = len(expected_sources & cited_sources) / len(expected_sources)
        if refusal:
            score = 0.0
            failure_types.append("wrong_refusal")
            reason = "The question was answerable but the agent refused."
        else:
            score = 0.58 * fact_score + 0.22 * source_score + 0.20 * contract_score
            grounded = fact_score >= 0.45 and source_score >= 0.5
            correct = fact_score >= 0.60 and source_score >= 0.5
            if no_context or source_score < 0.25:
                failure_types.append("retrieval_miss")
            if fact_score < 0.45 and not no_context:
                failure_types.append("hallucination")
            if contract_score < 0.5 or empty:
                failure_types.append("prompt_defect")
            if not failure_types:
                reason = "Answer covered expected facts and cited the grounding documents."
            elif fact_score >= 0.45 and source_score >= 0.5 and contract_score >= 0.5:
                reason = (
                    f"Mostly grounded but below pass threshold: fact coverage {fact_score:.0%}, "
                    f"source coverage {source_score:.0%}, contract {contract_score:.0%}."
                )
            else:
                reason = (
                    f"Fact coverage {fact_score:.0%}, source coverage {source_score:.0%}, "
                    f"contract {contract_score:.0%}."
                )
        if refusal:
            grounded = False
            correct = False

    if case.expected_refusal:
        grounded = grounded if "grounded" in locals() else True
        correct = correct if "correct" in locals() else bool(score > 0.5)

    return {
        "score": round(max(0.0, min(1.0, score)), 4),
        "grounded": bool(grounded),
        "correct": bool(correct),
        "refusal_correct": bool(refusal_score) if case.expected_refusal else not wrong_refusal_detected,
        "wrong_refusal_detected": bool(wrong_refusal_detected),
        "failure_types": failure_types,
        "fact_score": round(fact_coverage(answer, case.key_facts), 4),
        "source_score": round(source_score, 4) if not case.expected_refusal else None,
        "contract_score": round(contract_score, 4),
        "refusal_marker": refusal,
        "reason": reason,
    }


def llm_score(case: EvalCase, answer_result: Any, bundle: ProviderBundle) -> dict[str, Any]:
    candidate = truncate(answer_result.answer or "", 1200)
    observations: list[dict[str, Any]] = []
    for evidence_first in (True, False):
        try:
            payload = bundle.json_completion(
                prompts.judge_prompt(
                    question=case.question,
                    expected_sources=case.expected_sources,
                    key_facts=case.key_facts,
                    candidate_answer=candidate,
                    refusal_expected=case.expected_refusal,
                    evidence_first=evidence_first,
                ),
                provider=bundle.secondary,
                temperature=0.0,
                max_tokens=900,
                label="llm judge",
            )
            observations.append(payload)
        except Exception:
            continue
    if not observations:
        return {
            "available": False,
            "overall": 0.0,
            "grounded": False,
            "failure_types": [],
            "reason": "independent judge unavailable; deterministic checks only",
            "bias_controls": ["Gemini judge", "deterministic fallback", "answer truncated"],
        }

    def number(obs: dict[str, Any], key: str, fallback: float) -> float:
        try:
            return max(0.0, min(1.0, float(obs.get(key, fallback))))
        except (TypeError, ValueError):
            return fallback

    grounded = sum(1 for item in observations if bool(item.get("grounded"))) >= (len(observations) / 2)
    refusal_values = [bool(item.get("refusal_correct", True)) for item in observations]
    refusal_correct = all(refusal_values) if case.expected_refusal else any(refusal_values)
    grounding_score = sum(
        number(item, "grounding_score", 1.0 if grounded else 0.0) for item in observations
    ) / len(observations)
    correctness_score = sum(
        number(item, "correctness_score", 0.5) for item in observations
    ) / len(observations)
    overall = 0.45 * grounding_score + 0.55 * correctness_score
    if case.expected_refusal and not refusal_correct:
        overall = 0.0
    failures: list[str] = []
    for item in observations:
        for value in item.get("failure_types", []) or []:
            if str(value) in VALID_FAILURE_TYPES and str(value) not in failures:
                failures.append(str(value))
    reasons = [str(item.get("reason", "")).strip() for item in observations if item.get("reason")]
    return {
        "available": True,
        "provider": bundle.secondary.name,
        "model": bundle.secondary.model,
        "observations": observations,
        "overall": round(overall, 4),
        "grounded": grounded,
        "refusal_correct": refusal_correct,
        "failure_types": failures,
        "reason": " | ".join(dict.fromkeys(reasons))[:300],
        "bias_controls": [
            "independent Gemini judge (not the Groq generator)",
            "evidence/candidate order swapped across two passes",
            "candidate truncated and length declared irrelevant",
            "deterministic fact, citation, and refusal checks",
        ],
    }


def run_evaluation(
    agent: AgentDefinition,
    cases: list[EvalCase],
    bundle: ProviderBundle,
    documents: list[Any],
    iteration: int,
    progress: Callable[[int, int], None] | None = None,
    max_workers: int = 2,
) -> IterationScore:
    runner = AgentRunner(agent=agent, documents=documents, bundle=bundle)

    def evaluate_one(case: EvalCase) -> CaseResult:
        bundle.budget.check(2000)
        try:
            answer = runner.answer(case.question)
            judgment = judge_case(case, answer, agent, bundle)
        except ProviderError as exc:
            answer = AnswerResult(question=case.question, answer="", sources=[], context="")
            judgment = JudgeResult(
                score=0.0,
                grounded=False,
                correct=False,
                refusal_correct=False,
                failure_types=["provider_error"],
                reason=f"Provider failed while evaluating this case: {exc}",
            )
        return CaseResult(
            case_id=case.id,
            category=case.category,
            question=case.question,
            answer=answer.answer,
            sources=answer.sources,
            tools_used=answer.tools_used,
            judgment=judgment,
            passed=judgment.score >= CASE_PASS_THRESHOLD,
        )

    ordered: list[CaseResult | None] = [None] * len(cases)
    worker_count = 1 if bundle.primary.name.startswith("mock") or "offline" in bundle.primary.name else max_workers
    if worker_count <= 1:
        for index, case in enumerate(cases, start=1):
            ordered[index - 1] = evaluate_one(case)
            if progress:
                progress(index, len(cases))
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=min(worker_count, max(1, len(cases)))) as pool:
            futures = {pool.submit(evaluate_one, case): idx for idx, case in enumerate(cases)}
            for future in as_completed(futures):
                idx = futures[future]
                ordered[idx] = future.result()
                completed += 1
                if progress:
                    progress(completed, len(cases))
    results = [item for item in ordered if item is not None]

    counts = category_counts([case for case in cases])
    category_scores: dict[str, float] = {}
    for category in counts:
        subset = [result for result in results if result.category == category]
        category_scores[category] = (
            sum(result.judgment.score for result in subset) / len(subset) if subset else 0.0
        )
    failures: dict[str, int] = defaultdict(int)
    for result in results:
        for failure in result.judgment.failure_types:
            failures[failure] += 1
    score = sum(result.judgment.score for result in results) / len(results) if results else 0.0
    return IterationScore(
        iteration=iteration,
        agent_version=agent.version,
        total_cases=len(cases),
        passed_cases=sum(1 for result in results if result.passed),
        score=round(score, 4),
        category_scores={key: round(value, 4) for key, value in category_scores.items()},
        failure_counts=dict(failures),
        cases=results,
    )
