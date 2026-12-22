from __future__ import annotations

import re
from typing import Any

from . import prompts
from .generator import agent_summary
from .models import AgentDefinition, ChangeRecord, IterationScore
from .providers import ProviderBundle
from .utils import unique_strings


def classify_failures(scorecard: IterationScore) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for result in scorecard.cases:
        for failure in result.judgment.failure_types:
            grouped.setdefault(failure, []).append(result.case_id)
    return grouped


def critique_failures(
    scorecard: IterationScore,
    agent: AgentDefinition,
    bundle: ProviderBundle,
) -> dict[str, dict[str, Any]]:
    failures = classify_failures(scorecard)
    diagnoses: dict[str, dict[str, Any]] = {
        category: {
            "case_ids": case_ids,
            "root_cause": f"{len(case_ids)} case(s) exhibited {category}.",
            "targeted_fix": f"Apply a narrow {category} patch without regenerating the agent.",
        }
        for category, case_ids in failures.items()
    }
    if not failures:
        return diagnoses
    details = []
    for category, case_ids in failures.items():
        for case_id in case_ids:
            result = next(item for item in scorecard.cases if item.case_id == case_id)
            details.append(
                f"{case_id} [{category}] Q: {result.question}\n"
                f"A: {result.answer[:400]}\nJudge: {result.judgment.reason}"
            )
    try:
        payload = bundle.json_completion(
            prompts.critic_prompt(
                failures="\n".join(details[:24]),
                agent_summary=agent_summary(agent),
                score=scorecard.score,
            ),
            provider=bundle.secondary,
            temperature=0.0,
            max_tokens=2000,
            label="critic",
        )
        for item in payload.get("diagnoses", []) or []:
            if not isinstance(item, dict):
                continue
            category = str(item.get("category", ""))
            if category not in failures:
                continue
            diagnoses[category] = {
                "case_ids": unique_strings(
                    [str(value) for value in item.get("case_ids", []) or []]
                )
                or failures[category],
                "root_cause": str(item.get("root_cause") or diagnoses[category]["root_cause"]),
                "targeted_fix": str(item.get("targeted_fix") or diagnoses[category]["targeted_fix"]),
            }
    except Exception:
        pass
    return diagnoses


def apply_targeted_fixes(
    agent: AgentDefinition,
    scorecard: IterationScore,
    bundle: ProviderBundle,
) -> tuple[list[ChangeRecord], dict[str, dict[str, Any]]]:
    before = scorecard.score
    failures = classify_failures(scorecard)
    diagnoses = critique_failures(scorecard, agent, bundle)
    changes: list[ChangeRecord] = []

    if "retrieval_miss" in failures:
        old_top_k = int(agent.retrieval.get("top_k", 5))
        old_threshold = float(agent.retrieval.get("score_threshold", 0.12))
        agent.retrieval["top_k"] = min(12, old_top_k + 2)
        agent.retrieval["score_threshold"] = max(0.0, round(old_threshold - 0.03, 3))
        changes.append(
            ChangeRecord(
                iteration=scorecard.iteration,
                component="retrieval",
                change=(
                    f"top_k {old_top_k} -> {agent.retrieval['top_k']}; "
                    f"score_threshold {old_threshold} -> {agent.retrieval['score_threshold']}"
                ),
                why=diagnoses["retrieval_miss"]["root_cause"],
                addressed_failures=failures["retrieval_miss"],
                score_before=before,
            )
        )

    if "hallucination" in failures:
        instruction = (
            "Unsupported-detail rule: every factual clause must be traceable to the cited context; "
            "omit any detail that is not explicitly present."
        )
        if instruction not in agent.system_prompt:
            agent.system_prompt += "\n" + instruction
        citation_rule = str(agent.output_contract.get("citation_rule", ""))
        if "explicitly present" not in citation_rule:
            agent.output_contract["citation_rule"] = (
                citation_rule + " Only cite claims that are explicitly present in the cited chunk."
            ).strip()
        changes.append(
            ChangeRecord(
                iteration=scorecard.iteration,
                component="system_prompt+citation_rule",
                change="Added unsupported-detail rule and tightened citation rule.",
                why=diagnoses["hallucination"]["root_cause"],
                addressed_failures=failures["hallucination"],
                score_before=before,
            )
        )

    if "wrong_refusal" in failures:
        refusal_cases = [
            result for result in scorecard.cases if result.case_id in failures["wrong_refusal"]
        ]
        scope_leaks = [result for result in refusal_cases if result.category == "out_of_scope"]
        over_refusals = [result for result in refusal_cases if result.category != "out_of_scope"]
        change_notes: list[str] = []
        if scope_leaks:
            leak_rule = (
                "Must-refuse rule: a request matching a must-refuse topic is refused even when "
                "document text was retrieved. Never give a personal opinion, recommendation, "
                "legal conclusion, or individual employee detail in place of a refusal."
            )
            if leak_rule not in agent.refusal_policy:
                agent.refusal_policy += "\n" + leak_rule
                if agent.must_refuse:
                    agent.refusal_policy += "\nRefuse requests for: " + "; ".join(agent.must_refuse) + "."
                agent.system_prompt += (
                    "\nMust-refuse rule: do not answer opinion, legal-advice, or confidential-record "
                    "requests substantively; refuse them even when related policy text is retrieved."
                )
            change_notes.append("Strengthened must-refuse enforcement for out-of-scope leaks.")
        if over_refusals:
            rule = (
                "Decision rule: refuse only when required evidence is absent or the topic is explicitly "
                "out of scope; otherwise answer from the retrieved evidence. Ambiguous wording is not "
                "a reason to refuse when the documents clearly cover the topic."
            )
            if rule not in agent.refusal_policy:
                agent.refusal_policy += "\n" + rule
                agent.system_prompt += (
                    "\nScope rule: do not refuse a covered question merely because the wording is ambiguous; "
                    "answer the supported part and name any unsupported part."
                )
            change_notes.append("Added covered-versus-out-of-scope decision rule for answerable refusals.")
        if change_notes:
            changes.append(
                ChangeRecord(
                    iteration=scorecard.iteration,
                    component="refusal_policy+system_prompt",
                    change=" ".join(change_notes),
                    why=diagnoses["wrong_refusal"]["root_cause"],
                    addressed_failures=failures["wrong_refusal"],
                    score_before=before,
                )
            )

    if "prompt_defect" in failures:
        reminder = (
            "Output rule: follow the required sections exactly, stay within the word limit, and keep "
            "the answer concise."
        )
        if reminder not in agent.system_prompt:
            agent.system_prompt += "\n" + reminder
        current = int(agent.output_contract.get("max_words", 220))
        agent.output_contract["max_words"] = max(120, current - 40)
        changes.append(
            ChangeRecord(
                iteration=scorecard.iteration,
                component="output_contract+system_prompt",
                change=f"Added output reminder; max_words {current} -> {agent.output_contract['max_words']}.",
                why=diagnoses["prompt_defect"]["root_cause"],
                addressed_failures=failures["prompt_defect"],
                score_before=before,
            )
        )

    if not changes:
        reminder = (
            "Quality rule: reread the question, use the closest retrieved evidence, and answer every "
            "supported part before adding caveats."
        )
        if reminder not in agent.system_prompt:
            agent.system_prompt += "\n" + reminder
        changes.append(
            ChangeRecord(
                iteration=scorecard.iteration,
                component="system_prompt",
                change="Added a general answer-completeness reminder after no score improvement.",
                why=f"Score {before:.3f} remained below target with no classified failures.",
                addressed_failures=[result.case_id for result in scorecard.cases if not result.passed],
                score_before=before,
            )
        )

    agent.version = bump_version(agent.version)
    agent.change_log.extend([change.to_dict() for change in changes])
    return changes, diagnoses


def bump_version(version: str) -> str:
    match = re.search(r"(\d+)", version)
    if not match:
        return "v2"
    return f"v{int(match.group(1)) + 1}"


def remaining_failures(scorecard: IterationScore) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for result in scorecard.cases:
        if result.passed:
            continue
        failures.append(
            {
                "case_id": result.case_id,
                "category": result.category,
                "question": result.question,
                "score": result.judgment.score,
                "failure_types": result.judgment.failure_types,
                "reason": result.judgment.reason,
                "answer_excerpt": result.answer[:400],
            }
        )
    return failures
