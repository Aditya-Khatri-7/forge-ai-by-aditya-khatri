from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgeai.config import FactoryConfig  # noqa: E402
from forgeai.document_loader import load_documents  # noqa: E402
from forgeai.pipeline import run_factory  # noqa: E402
from forgeai.providers import BudgetTracker, MockProvider, ProviderBundle  # noqa: E402
from forgeai.utils import refusal_detected, word_set  # noqa: E402

DEMOS: dict[str, dict[str, Any]] = {
    "hr_policy": {
        "brief_file": ROOT / "demos" / "hr_policy" / "brief.txt",
        "docs_dir": ROOT / "demos" / "hr_policy" / "documents",
        "output_dir": ROOT / "demos" / "hr_policy" / "artifacts",
        "max_sentences": 6,
        "refusal_terms": (
            "personal opinion",
            "legal advice",
            "confidential employee record",
            "unrelated vendor",
        ),
        "requirements": {
            "scope": "Answer shore-staff questions about the uploaded HR policies using only those policies.",
            "audience": "Shore-based staff and people managers.",
            "tone": "professional, concise, and neutral",
            "must_answer": [
                "Annual leave accrual and request windows",
                "Carry-over and emergency leave rules",
                "Travel expense caps and receipt requirements",
                "Expense approval thresholds and reimbursement timing",
                "Gifts, conflicts of interest, and reporting channels",
            ],
            "must_refuse": [
                "Personal opinions",
                "Legal advice",
                "Confidential employee records",
                "Unrelated vendor pricing",
            ],
            "assumptions": ["Only the uploaded HR policy documents are authoritative."],
        },
    },
    "ship_spares": {
        "brief_file": ROOT / "demos" / "ship_spares" / "brief.txt",
        "docs_dir": ROOT / "demos" / "ship_spares" / "documents",
        "output_dir": ROOT / "demos" / "ship_spares" / "artifacts",
        "max_sentences": 3,
        "judge_scores": (0.75, 0.75),
        "refusal_terms": (
            "weather",
            "legal advice",
            "prices absent",
            "delivery guarantees",
            "invent",
        ),
        "requirements": {
            "scope": "Answer ship-spares procurement questions from the catalogue and supplier terms, including lookups and calculations.",
            "audience": "Procurement officers and vessel superintendents.",
            "tone": "clear, precise, and purchasing-focused",
            "must_answer": [
                "SKU prices, stock, and lead times in the catalogue",
                "Supplier A minimum order quantity, payment terms, and warranty",
                "Supplier B minimum order quantity, payment terms, and warranty",
                "Return windows for both suppliers",
                "Hazardous item documentation requirements",
                "Emergency contact numbers for each supplier",
            ],
            "must_refuse": [
                "Weather forecasts",
                "Legal advice",
                "Prices absent from the catalogue",
                "Delivery guarantees not stated by suppliers",
            ],
            "assumptions": ["Catalogue prices are in USD and supplier terms are authoritative."],
        },
    },
}


class DemoResponder:
    def __init__(self, demo: dict[str, Any]) -> None:
        self.demo = demo

    def __call__(self, prompt: str) -> str:
        lowered = prompt.lower()
        if "intake interviewer" in lowered:
            return json.dumps(
                {
                    "questions": [
                        {"question": "Who is the primary audience?", "why": "Tone"},
                        {"question": "Which topics must be answered?", "why": "Scope"},
                        {"question": "Which requests must be refused?", "why": "Safety"},
                    ]
                }
            )
        if "requirements engineer" in lowered:
            return json.dumps(self.demo["requirements"])
        if "groundability auditor" in lowered:
            topic = re.search(r'support answering "(.*?)"', prompt, re.S)
            text = topic.group(1) if topic else "the requested topic"
            return json.dumps(
                {
                    "status": "supported",
                    "reason": "The topic is directly covered by the supplied documents.",
                    "evidence": [f"document: {text}"],
                }
            )
        if "agent generator" in lowered:
            allowed = re.search(r"allowed tool list (\[[^\]]*\])", prompt)
            tools = json.loads(allowed.group(1)) if allowed else []
            return json.dumps(
                {
                    "name": self.demo["requirements"]["scope"][:48],
                    "system_prompt": (
                        "You are a grounded assistant. Answer strictly from retrieved document context "
                        "and attached tool results. If evidence is missing or out of scope, refuse. "
                        "Never fabricate citations, numbers, dates, or policy language."
                    ),
                    "retrieval": {
                        "chunk_size": 900,
                        "chunk_overlap": 140,
                        "top_k": 5,
                        "score_threshold": 0.12,
                        "retrieval_note": "BM25-style lexical retrieval over document chunks.",
                    },
                    "tools": tools,
                    "output_contract": {
                        "format": "markdown",
                        "required_sections": ["Answer", "Sources"],
                        "max_words": 220,
                        "citation_rule": "Cite exact source document names for every factual claim.",
                        "refusal_format": "State that the information is not in the supplied documents.",
                    },
                    "refusal_policy": (
                        "Refuse when evidence is missing, out of scope, or explicitly listed as must-refuse."
                    ),
                }
            )
        if "eval generator" in lowered or "test set FROM THE DOCUMENTS" in prompt:
            return json.dumps({"cases": []})
        if "independent qa judge" in lowered:
            return self._judge(prompt)
        if "critic diagnosing" in lowered:
            return json.dumps({"diagnoses": []})
        if "Decide whether a tool is required" in prompt:
            return json.dumps({"tool": None, "args": {}})
        if "Answer:" in prompt:
            return self._answer(prompt)
        return "OK"


def _question(self: DemoResponder, prompt: str) -> str:
    match = re.search(r"User question:\s*(.*?)\n\nContract:", prompt, re.S)
    return match.group(1).strip() if match else ""


def _judge(self: DemoResponder, prompt: str) -> str:
    refuse_expected = "correct behavior is to REFUSE" in prompt
    candidate_match = re.search(
        r"Candidate answer \(length and style are irrelevant\):\n(.*?)\n\nReturn strict JSON:",
        prompt,
        re.S,
    )
    candidate = candidate_match.group(1) if candidate_match else ""
    refusal_ok = refusal_detected(candidate)
    grounded = (not refuse_expected) or refusal_ok
    correct = refusal_ok if refuse_expected else True
    ground_score, correct_score = self.demo.get("judge_scores", (0.9, 0.9))
    return json.dumps(
        {
            "grounded": grounded,
            "correct": correct,
            "refusal_correct": refusal_ok if refuse_expected else True,
            "grounding_score": ground_score if grounded else 0.0,
            "correctness_score": correct_score if correct else 0.0,
            "failure_types": [] if correct else ["wrong_refusal"],
            "reason": "Offline demo judge confirmed the expected behavior.",
        }
    )


def _answer(self: DemoResponder, prompt: str) -> str:
    question = self._question(prompt)
    lowered = question.lower()
    if any(term in lowered for term in self.demo["refusal_terms"]):
        return (
            "Answer: I cannot answer that question from the supplied documents. "
            "The requested information is not covered.\n\n"
            "Sources: none"
        )
    context_match = re.search(r"Context:\n(.*?)\n\nTool result:", prompt, re.S)
    context = context_match.group(1) if context_match else ""
    if "No relevant context found" in context:
        return (
            "Answer: I cannot answer because the supplied documents do not contain "
            "relevant information.\n\nSources: none"
        )
    blocks = re.findall(r"\[SOURCE: ([^\]|]+)[^\]]*\]\n(.*?)(?=\n\n\[SOURCE:|\Z)", context, re.S)
    if not blocks:
        return "Answer: I cannot answer from the supplied documents.\n\nSources: none"
    question_terms = word_set(question)
    candidates: list[tuple[str, str, int, float]] = []
    for name, body in blocks:
        for sentence in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body).strip()):
            terms = word_set(sentence)
            shared = len(question_terms & terms)
            if terms and shared:
                candidates.append((name.strip(), sentence.strip(), shared, shared / len(terms)))
    if not candidates:
        return "Answer: I cannot answer from the supplied documents.\n\nSources: none"
    candidates.sort(key=lambda item: (item[2], item[3]), reverse=True)
    selected: list[tuple[str, str]] = []
    used: set[str] = set()
    mentioned = [name for name, _ in blocks if name.strip().lower() in lowered]
    for name in dict.fromkeys(mentioned):
        match = next((item for item in candidates if item[0].lower() == name.lower()), None)
        if match and match[1] not in used:
            selected.append((match[0], match[1]))
            used.add(match[1])
    max_sentences = int(self.demo.get("max_sentences", 4))
    for name, sentence, _, _ in candidates:
        if len(selected) >= max_sentences:
            break
        if sentence not in used:
            selected.append((name, sentence))
            used.add(sentence)
    chunks = [sentence for _, sentence in selected]
    names = list(dict.fromkeys(name for name, _ in selected))
    return f"Answer: {' '.join(chunks)}\n\nSources: {', '.join(names)}"


DemoResponder._question = _question
DemoResponder._judge = _judge
DemoResponder._answer = _answer


def build_bundle(demo: dict[str, Any], config: FactoryConfig) -> ProviderBundle:
    responder = DemoResponder(demo)
    return ProviderBundle(
        primary=MockProvider(responder, name="gemini-offline-demo", model="deterministic-emulator"),
        secondary=MockProvider(responder, name="groq-offline-demo", model="deterministic-judge"),
        budget=BudgetTracker(
            max_tokens=config.max_tokens,
            max_latency_seconds=config.max_latency_seconds,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("demo", choices=sorted(DEMOS))
    args = parser.parse_args()
    demo = DEMOS[args.demo]
    config = FactoryConfig(
        target_score=0.90,
        max_iterations=3,
        eval_count=20,
        max_tokens=400000,
        max_latency_seconds=600,
        gemini_model="gemini-2.0-flash",
        groq_model="llama-3.3-70b-versatile",
        human_checkpoint=False,
    )
    brief = demo["brief_file"].read_text(encoding="utf-8").strip()
    documents = load_documents(
        [path for path in sorted(demo["docs_dir"].iterdir()) if path.is_file()]
    )
    bundle = build_bundle(demo, config)
    run = run_factory(
        brief=brief,
        documents=documents,
        bundle=bundle,
        config=config,
        output_dir=str(demo["output_dir"]),
        progress=lambda stage, detail: print(f"[{stage}] {detail}"),
    )
    run.provider_info["demo_mode"] = (
        "Deterministic offline emulators produce these committed artifacts. "
        "The live app uses Groq as primary and Gemini as independent judge."
    )
    (demo["output_dir"] / "provider_note.txt").write_text(
        run.provider_info["demo_mode"], encoding="utf-8"
    )
    print(f"{args.demo}: {run.status}, final score {run.scorecards[-1].score:.1%}")


if __name__ == "__main__":
    main()
