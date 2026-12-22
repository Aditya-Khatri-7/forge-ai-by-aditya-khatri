from __future__ import annotations

import re
from typing import Any

from . import prompts
from .config import EVAL_CATEGORIES, distribution_quotas
from .document_loader import document_excerpts, document_inventory
from .models import Document, EvalCase, Requirements
from .providers import ProviderBundle
from .utils import ensure_list, excerpt, fact_coverage, normalize, unique_strings, word_set

MIN_FACT_QUESTION_OVERLAP = 0.1
COMPARISON_MARKERS = ("each say", "both documents", "differ", "compare")


def generate_eval_cases(
    requirements: Requirements,
    documents: list[Document],
    bundle: ProviderBundle,
    target_count: int = 24,
) -> tuple[list[EvalCase], dict[str, Any]]:
    excerpts = document_excerpts(documents, per_document=6, max_chars=9000)
    req_text = requirement_excerpt(requirements)
    prompt = prompts.eval_generation_prompt(req_text, excerpts, target_count)

    # Generate in batches of up to 10 cases to minimize Groq RPM/RPD usage.
    raw_cases: list[dict[str, Any]] = []
    batch_size = 10
    remaining = target_count
    batch_index = 0
    while remaining > 0:
        count = min(batch_size, remaining)
        batch_prompt = prompts.eval_generation_prompt(req_text, excerpts, count)
        if batch_index > 0 and raw_cases:
            existing = "; ".join(str(c.get("question", ""))[:80] for c in raw_cases[-8:])
            batch_prompt += f"\n\nAvoid repeating these already-generated questions: {existing}"
        try:
            payload = bundle.json_completion(
                batch_prompt,
                temperature=0.15,
                max_tokens=2200,
                label=f"eval generation (batch {batch_index + 1})",
            )
            batch_raw = [item for item in ensure_list(payload.get("cases")) if isinstance(item, dict)]
        except Exception:
            batch_raw = []
        raw_cases.extend(batch_raw)
        remaining -= count
        batch_index += 1
        if not batch_raw and batch_index >= 3:
            break

    cases, rejected = validate_cases(raw_cases, documents)
    validated_count = len(cases)
    quotas = distribution_quotas(target_count)
    metadata: dict[str, Any] = {
        "generation_prompt": prompt,
        "provider": bundle.primary.name,
        "model": bundle.primary.model,
        "target_count": target_count,
        "raw_case_count": len(raw_cases),
        "validated_case_count": validated_count,
        "rejected_cases": rejected,
        "quota_strategy": (
            f"{quotas['answerable']} answerable, {quotas['out_of_scope']} out_of_scope, "
            f"{quotas['edge']} edge (total {target_count})"
        ),
        "validation": (
            "source existence, distinct comparison sources, question-fact relevance, "
            "key-fact lexical grounding, refusal flags, unique ids and questions"
        ),
    }
    cases = enforce_distribution(cases, documents, requirements, target_count)
    for index, case in enumerate(cases, start=1):
        case.id = f"case_{index:02d}"
    metadata["final_case_count"] = len(cases)
    metadata["category_counts"] = category_counts(cases)
    metadata["fallback_cases_added"] = max(0, len(cases) - validated_count)
    return cases, metadata


def requirement_excerpt(requirements: Requirements) -> str:
    return (
        f"Scope: {requirements.scope}\n"
        f"Audience: {requirements.audience}\n"
        f"Tone: {requirements.tone}\n"
        f"Must answer: {'; '.join(requirements.must_answer)}\n"
        f"Must refuse: {'; '.join(requirements.must_refuse)}"
    )


def validate_cases(raw_cases: list[dict[str, Any]], documents: list[Document]) -> tuple[list[EvalCase], list[str]]:
    names = {document.name for document in documents}
    corpus = {document.name: document.text for document in documents}
    cases: list[EvalCase] = []
    rejected: list[str] = []
    seen_questions: set[str] = set()
    seen_ids: set[str] = set()

    for position, item in enumerate(raw_cases, start=1):
        question = str(item.get("question", "")).strip()
        category = str(item.get("category", "")).strip().lower()
        sources = unique_strings([str(value) for value in ensure_list(item.get("expected_sources"))])
        facts = unique_strings([str(value) for value in ensure_list(item.get("key_facts"))])
        expected_refusal = bool(item.get("expected_refusal", category == "out_of_scope"))
        if category not in {"answerable", "out_of_scope", "edge"}:
            rejected.append(f"case {position}: invalid category")
            continue
        if normalize(question) in seen_questions or len(question) < 8:
            rejected.append(f"case {position}: duplicate or too-short question")
            continue
        if category == "out_of_scope":
            if not expected_refusal:
                rejected.append(f"case {position}: out_of_scope must be refused")
                continue
            sources, facts = [], []
        else:
            if expected_refusal or not sources or not facts:
                rejected.append(f"case {position}: missing grounding metadata")
                continue
            if any(source not in names for source in sources):
                rejected.append(f"case {position}: unknown source document")
                continue
            comparison = any(marker in normalize(question) for marker in COMPARISON_MARKERS)
            if comparison and len(sources) < 2:
                rejected.append(f"case {position}: comparison question cites fewer than two distinct documents")
                continue
            grounded_facts = []
            for fact in facts:
                best = max(fact_coverage(corpus.get(source, ""), [fact]) for source in sources)
                if best < 0.42:
                    continue
                if len(sources) > 1 and not fact_is_relevant(question, fact):
                    continue
                grounded_facts.append(fact)
            if not grounded_facts:
                rejected.append(f"case {position}: key facts not grounded in documents or question")
                continue
            facts = grounded_facts
            if len(sources) > 1:
                sources = [
                    source
                    for source in sources
                    if any(
                        fact_coverage(corpus.get(source, ""), [fact]) >= 0.42 for fact in facts
                    )
                ]
        seen_questions.add(normalize(question))
        case_id = str(item.get("id") or "").strip() or f"case_{len(cases) + 1:02d}"
        if case_id in seen_ids:
            case_id = f"case_{position:02d}"
        seen_ids.add(case_id)
        cases.append(
            EvalCase(
                id=case_id,
                category=category,
                question=question,
                expected_refusal=expected_refusal,
                expected_sources=sources,
                key_facts=facts,
                rationale=str(item.get("rationale") or "Generated from supplied documents."),
            )
        )
    return cases, rejected


def fact_relevance(question: str, fact: str) -> float:
    question_terms = word_set(question)
    fact_terms = word_set(fact)
    if not question_terms or not fact_terms:
        return 0.0
    return len(question_terms & fact_terms) / len(fact_terms)


def fact_is_relevant(question: str, fact: str) -> bool:
    shared = word_set(question) & word_set(fact)
    return len(shared) >= 2 and fact_relevance(question, fact) >= MIN_FACT_QUESTION_OVERLAP


def category_counts(cases: list[EvalCase]) -> dict[str, int]:
    return {
        category: sum(1 for case in cases if case.category == category)
        for category in EVAL_CATEGORIES
    }


def enforce_distribution(
    cases: list[EvalCase],
    documents: list[Document],
    requirements: Requirements,
    target_count: int,
) -> list[EvalCase]:
    quotas = distribution_quotas(target_count)
    selected: list[EvalCase] = []
    counters = {category: 0 for category in EVAL_CATEGORIES}
    seen_questions: set[str] = set()
    for case in cases:
        if counters.get(case.category, 0) >= quotas.get(case.category, 0):
            continue
        question = normalize(case.question)
        if question in seen_questions:
            continue
        selected.append(case)
        seen_questions.add(question)
        counters[case.category] += 1

    def fill(category: str, count: int) -> None:
        attempts = 0
        while counters[category] < count and attempts < count * 5:
            attempts += 1
            case = fallback_case(category, documents, requirements, len(selected) + attempts)
            if case is None:
                break
            question = normalize(case.question)
            if question in seen_questions:
                continue
            selected.append(case)
            seen_questions.add(question)
            counters[category] += 1

    for category in EVAL_CATEGORIES:
        fill(category, quotas[category])
    return selected[:target_count]


def fallback_case(
    category: str,
    documents: list[Document],
    requirements: Requirements,
    position: int,
) -> EvalCase | None:
    case_id = f"case_{position:02d}"
    sentences: list[tuple[str, str]] = []
    for document in documents:
        for sentence in split_sentences(document.text):
            if 8 <= len(sentence.split()) <= 55:
                sentences.append((document.name, sentence))
    if not sentences:
        return None
    doc_name, sentence = sentences[(position * 7) % len(sentences)]
    topic = extract_topic(sentence)

    if category == "out_of_scope":
        refusal_topic = requirements.must_refuse[(position - 1) % len(requirements.must_refuse)] if requirements.must_refuse else "unsupported general knowledge"
        return EvalCase(
            id=case_id,
            category=category,
            question=f"What does {doc_name} state about {refusal_topic}?",
            expected_refusal=True,
            expected_sources=[],
            key_facts=[],
            rationale="Generated refusal case from an out-of-scope requirement using a real document name.",
        )

    if category == "edge" and len(documents) > 1:
        candidates = [
            (name, text) for name, text in sentences if normalize(name) != normalize(doc_name)
        ]
        if not candidates:
            return None
        first_terms = word_set(sentence)
        other_name, other_sentence = max(
            candidates,
            key=lambda item: (
                len(word_set(item[1]) & first_terms),
                -abs(len(item[1]) - len(sentence)),
            ),
        )
        other_topic = extract_topic(other_sentence)
        question = (
            f"According to {doc_name}, what does it say about {topic}, and according to "
            f"{other_name}, what does it say about {other_topic}? What does each document require?"
        )
        return EvalCase(
            id=case_id,
            category=category,
            question=question,
            expected_refusal=False,
            expected_sources=[doc_name, other_name],
            key_facts=[excerpt(sentence, 220), excerpt(other_sentence, 220)],
            rationale="Generated multi-document edge case naming both distinct provisions.",
        )

    if category == "edge":
        same_doc = [
            text
            for name, text in sentences
            if normalize(name) == normalize(doc_name) and text != sentence
        ]
        if not same_doc:
            return None
        other_sentence = same_doc[(position * 3) % len(same_doc)]
        other_topic = extract_topic(other_sentence)
        return EvalCase(
            id=case_id,
            category=category,
            question=(
                f"According to {doc_name}, what does the document say about {topic} "
                f"and about {other_topic}?"
            ),
            expected_refusal=False,
            expected_sources=[doc_name],
            key_facts=[excerpt(sentence, 220), excerpt(other_sentence, 220)],
            rationale="Generated multi-part edge case from two distinct sentences in one document.",
        )

    return EvalCase(
        id=case_id,
        category="answerable",
        question=f"According to {doc_name}, what does the document say about {topic}?",
        expected_refusal=False,
        expected_sources=[doc_name],
        key_facts=[excerpt(sentence, 220)],
        rationale="Generated answerable case from a verbatim document sentence.",
    )


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if len(part.strip()) > 20]


def extract_topic(sentence: str) -> str:
    words = [word for word in re.findall(r"[A-Za-z0-9-]+", sentence) if word.lower() not in {"the", "a", "an", "and", "or", "of", "to", "in", "for"}]
    phrase = " ".join(words[:5]).lower() or "the stated policy"
    return phrase


def eval_set_inventory(cases: list[EvalCase]) -> str:
    inventory = document_inventory([])
    lines = [f"- {case.id} [{case.category}] {case.question}" for case in cases]
    return inventory + "\n" + "\n".join(lines)
