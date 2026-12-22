from __future__ import annotations

from typing import Any

from . import prompts
from .document_loader import document_excerpts, document_inventory
from .models import Document, GroundabilityFinding, GroundabilityReport, Requirements
from .providers import ProviderBundle
from .retrieval import RetrievalIndex
from .tools import infer_required_tools
from .utils import ensure_list, excerpt, normalize, stem_term, tokenize, unique_strings


def ask_clarifying_questions(brief: str, documents: list[Document], bundle: ProviderBundle) -> list[str]:
    payload = bundle.json_completion(
        prompts.intake_questions_prompt(brief, document_inventory(documents)),
        temperature=0.15,
        max_tokens=1400,
        label="intake questions",
    )
    questions = unique_strings(
        [
            str(item.get("question", "")).strip()
            for item in ensure_list(payload.get("questions"))
            if isinstance(item, dict)
        ]
    )
    return questions[:5]


def fallback_questions(brief: str, documents: list[Document]) -> list[str]:
    questions = [
        "Who is the primary audience and how technical are they?",
        "Which three to five topics must the agent answer from the documents?",
        "Which requests must the agent always refuse?",
        "What tone should the agent use?",
    ]
    if any(document.kind in {"csv", "pdf", "txt"} for document in documents):
        questions.append("Should the agent use live data, calculations, or only the supplied documents?")
    return questions[:5]


def build_requirements(
    brief: str,
    documents: list[Document],
    questions: list[str],
    answers: dict[str, str],
    bundle: ProviderBundle,
) -> Requirements:
    inventory = document_inventory(documents)
    qa_lines = []
    for question in questions:
        answer = answers.get(question, "").strip() or "No answer supplied; infer conservatively from the brief."
        qa_lines.append(f"Q: {question}\nA: {answer}")
    qa_text = "\n\n".join(qa_lines) or "No clarifications were requested."
    payload = bundle.json_completion(
        prompts.requirements_prompt(
            brief,
            inventory,
            qa_text,
            document_excerpts(documents, per_document=3, max_chars=6000),
        ),
        temperature=0.1,
        max_tokens=2600,
        label="requirements",
    )
    must_answer = unique_strings([str(value) for value in ensure_list(payload.get("must_answer"))])
    must_refuse = unique_strings([str(value) for value in ensure_list(payload.get("must_refuse"))])
    assumptions = unique_strings([str(value) for value in ensure_list(payload.get("assumptions"))])
    if not must_answer:
        must_answer = [
            f"Key facts from {document.name}" for document in documents[:5]
        ] or [brief[:160]]
    if not must_refuse:
        must_refuse = ["Requests unrelated to the supplied documents", "Requests for invented policy or prices"]
    return Requirements(
        brief=brief,
        scope=str(payload.get("scope") or brief).strip(),
        audience=str(payload.get("audience") or "General staff").strip(),
        tone=str(payload.get("tone") or "professional, clear, and concise").strip(),
        must_answer=must_answer[:8],
        must_refuse=must_refuse[:6],
        clarifying_questions=questions[:5],
        clarifications=answers,
        document_names=[document.name for document in documents],
        assumptions=assumptions,
        inferred_tools=infer_required_tools(
            brief,
            " ".join(must_answer + assumptions),
            documents,
        ),
    )


def add_inferred_tools(requirements: Requirements, documents: list[Document]) -> Requirements:
    requirements.inferred_tools = infer_required_tools(
        requirements.brief,
        " ".join(requirements.must_answer + requirements.assumptions),
        documents,
    )
    return requirements


def check_groundability(
    requirements: Requirements,
    documents: list[Document],
    bundle: ProviderBundle,
) -> GroundabilityReport:
    if not documents:
        return GroundabilityReport(
            unsupported=[
                GroundabilityFinding(topic=topic, status="unsupported", reason="No documents supplied")
                for topic in requirements.must_answer
            ],
            blocking=True,
            recommendation="Upload at least one source document before generating the agent.",
            method="deterministic-only",
        )

    index = RetrievalIndex(documents, chunk_size=1000, chunk_overlap=120)
    excerpts = document_excerpts(documents, per_document=4, max_chars=7000)
    supported: list[GroundabilityFinding] = []
    unsupported: list[GroundabilityFinding] = []
    methods: set[str] = set()

    for topic in requirements.must_answer:
        terms = word_terms(topic)
        hits = gather_evidence(index, topic, top_k=5)
        lexical_coverage = 0.0
        hit_names: list[str] = []
        if terms and hits:
            covered = set()
            for hit in hits:
                covered.update(word_terms(hit.chunk.text))
                hit_names.append(hit.chunk.doc_name)
            lexical_coverage = len(terms & covered) / len(terms)
        best_chunk_coverage = max((chunk_coverage(terms, hit.chunk.text) for hit in hits), default=0.0)

        anchor_terms = {term for term in terms if len(term) >= 4}
        anchor_coverage = 0.0
        if anchor_terms and hits:
            covered_anchors = set()
            for hit in hits:
                covered_anchors.update(anchor_terms & word_terms(hit.chunk.text))
            anchor_coverage = len(covered_anchors) / len(anchor_terms)

        # Hard block only when corpus-wide evidence is genuinely absent.
        if not hits or (lexical_coverage < 0.12 and best_chunk_coverage < 0.12 and anchor_coverage < 0.20):
            unsupported.append(
                GroundabilityFinding(
                    topic=topic,
                    status="unsupported",
                    reason=(
                        "No document chunk covers this topic "
                        f"(lexical coverage {lexical_coverage:.0%}, best chunk {best_chunk_coverage:.0%})."
                    ),
                )
            )
            methods.add("lexical-screen")
            continue

        topic_context = "\n\n".join(
            f"[{hit.chunk.doc_name} | chunk {hit.chunk.chunk_id}]\n{hit.chunk.text}"
            for hit in hits[:5]
        )
        audit_context = topic_context + "\n\n=== Document inventory excerpts ===\n" + excerpts
        payload = bundle.json_completion(
            prompts.groundability_prompt(topic, audit_context),
            temperature=0.0,
            max_tokens=1200,
            label="groundability",
        )
        status = normalize(str(payload.get("status", "")))
        evidence = unique_strings([str(item) for item in ensure_list(payload.get("evidence"))])
        evidence_text = " ".join(evidence)
        evidence_terms = word_terms(evidence_text)
        overlap = len(terms & evidence_terms) / max(1, len(terms))
        llm_supported = status == "supported" and bool(evidence)
        evidence_overlap_ok = overlap >= 0.15 or any(name.lower() in evidence_text.lower() for name in hit_names)

        if llm_supported and evidence_overlap_ok:
            supported.append(
                GroundabilityFinding(
                    topic=topic,
                    status="supported",
                    evidence=evidence,
                    reason=str(payload.get("reason", "Evidence found in supplied documents.")),
                )
            )
        elif lexical_coverage >= 0.50 or best_chunk_coverage >= 0.45:
            supported.append(
                GroundabilityFinding(
                    topic=topic,
                    status="supported",
                    evidence=[f"{hit.chunk.doc_name}: {excerpt(hit.chunk.text, 120)}" for hit in hits[:2]],
                    reason=(
                        f"Relevant document evidence found (coverage {lexical_coverage:.0%}, "
                        f"best chunk {best_chunk_coverage:.0%}); the agent must answer only the supported "
                        "part and refuse missing details."
                    ),
                )
            )
            methods.add("lexical-override")
        elif lexical_coverage >= 0.25 or best_chunk_coverage >= 0.25:
            supported.append(
                GroundabilityFinding(
                    topic=topic,
                    status="supported",
                    evidence=[f"{hit.chunk.doc_name}: {excerpt(hit.chunk.text, 120)}" for hit in hits[:2]],
                    reason=(
                        f"Partial document evidence found (coverage {lexical_coverage:.0%}, "
                        f"best chunk {best_chunk_coverage:.0%}). "
                        "The agent should answer only the supported part and refuse missing procedural details."
                    ),
                )
            )
            methods.add("lexical-partial-support")
        else:
            unsupported.append(
                GroundabilityFinding(
                    topic=topic,
                    status="unsupported",
                    evidence=evidence,
                    reason=str(payload.get("reason", "Auditor could not verify this topic in the documents.")),
                )
            )
        methods.add("llm-audit+lexical-verification")

    recommendation = ""
    if unsupported:
        recommendation = (
            "Narrow or remove these must-answer topics before generation. The factory will not "
            "generate an agent that is expected to guess across this gap."
        )
    return GroundabilityReport(
        supported=supported,
        unsupported=unsupported,
        blocking=bool(unsupported),
        recommendation=recommendation,
        method="+".join(sorted(methods)) or "none",
    )


def narrow_scope(requirements: Requirements, report: GroundabilityReport) -> Requirements:
    blocked = {normalize(item.topic) for item in report.unsupported}
    requirements.must_answer = [
        topic for topic in requirements.must_answer if normalize(topic) not in blocked
    ]
    for item in report.unsupported:
        refusal = f"Details not supported by documents: {item.topic}"
        if refusal not in requirements.must_refuse:
            requirements.must_refuse.append(refusal)
    requirements.assumptions.append(
        "Unsupported must-answer topics were removed after the groundability guard failed."
    )
    if not requirements.must_answer:
        requirements.must_answer = [
            f"Facts contained in {name}" for name in requirements.document_names[:3]
        ] or ["Only answer from supplied documents"]
    return requirements


def word_terms(text: str) -> set[str]:
    return {
        stem_term(term)
        for term in tokenize(text, remove_stopwords=True)
        if len(term) > 3
    }


def chunk_coverage(terms: set[str], text: str) -> float:
    if not terms:
        return 1.0
    chunk_terms = word_terms(text)
    return len(terms & chunk_terms) / len(terms)


def gather_evidence(index: RetrievalIndex, topic: str, top_k: int = 5) -> list[Any]:
    hits = index.search(topic, top_k=top_k, score_threshold=0.0)
    seen = {hit.chunk.chunk_id for hit in hits}
    terms = [term for term in tokenize(topic, remove_stopwords=True) if len(term) > 3]
    # Focused probes stabilize coverage when the LLM rewrites the topic abstractly.
    for size in (4, 3, 2):
        if len(terms) < size:
            continue
        for start in range(0, len(terms) - size + 1):
            query = " ".join(terms[start : start + size])
            for hit in index.search(query, top_k=2, score_threshold=0.0):
                if hit.chunk.chunk_id in seen:
                    continue
                seen.add(hit.chunk.chunk_id)
                hits.append(hit)
    hits.sort(key=lambda item: item.score, reverse=True)
    return hits[:top_k]


def requirement_excerpt(requirements: Requirements) -> str:
    return (
        f"Scope: {requirements.scope}\n"
        f"Audience: {requirements.audience}\n"
        f"Tone: {requirements.tone}\n"
        f"Must answer: {excerpt(', '.join(requirements.must_answer), 900)}\n"
        f"Must refuse: {excerpt(', '.join(requirements.must_refuse), 900)}\n"
        f"Assumptions: {excerpt(', '.join(requirements.assumptions), 600)}"
    )
