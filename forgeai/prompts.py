from __future__ import annotations

import json
from typing import Any

from .config import distribution_quotas


def _dump(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False)


def intake_questions_prompt(brief: str, document_inventory: str) -> str:
    return f"""You are ForgeAI's intake interviewer. Turn one admin brief into at most five clarifying questions.

Rules:
- Ask only questions whose answers materially change the agent definition.
- Prefer scope, audience, refusal boundaries, tone, and time sensitivity.
- Do not ask for information already present in the brief or document inventory.
- Ask fewer than five if fewer are needed. Never ask more than five.
- Questions must be answerable in one or two sentences by a non-technical admin.

Brief:
{brief}

Document inventory:
{document_inventory}

Return strict JSON:
{{
  "questions": [
    {{"question": "...", "why": "..."}}
  ]
}}"""


def requirements_prompt(
    brief: str,
    document_inventory: str,
    questions_and_answers: str,
    document_excerpts: str,
) -> str:
    return f"""You are ForgeAI's requirements engineer. Convert the brief and clarifications into a structured requirements document.

Rules:
- scope: one precise paragraph describing what the agent should do.
- audience: who will use it and their level of expertise.
- tone: professional, concise, and appropriate for the audience.
- must_answer: 4-8 concrete topics that the documents can support.
- must_refuse: 3-6 topics that must be refused even if the model could guess.
- assumptions: explicit assumptions made because information was missing.
- inferred_tools: only from [csv_lookup, calculator, open_meteo, current_date]; use [] when no tool is needed.
- Never invent document contents. If a requested topic is unsupported, keep it in must_answer but say so in assumptions.

Brief:
{brief}

Document inventory:
{document_inventory}

Clarifications:
{questions_and_answers}

Document excerpts:
{document_excerpts}

Return strict JSON:
{{
  "scope": "...",
  "audience": "...",
  "tone": "...",
  "must_answer": ["..."],
  "must_refuse": ["..."],
  "assumptions": ["..."],
  "inferred_tools": ["..."]
}}"""


def groundability_prompt(topic: str, document_excerpts: str) -> str:
    return f"""You are a skeptical groundability auditor. Decide whether the supplied documents can support answering "{topic}".

Rules:
- Status must be "supported" or "unsupported".
- Cite exact document names and short evidence phrases when supported.
- Mark unsupported when evidence is absent, ambiguous, or only implied by general knowledge.
- Do not be generous. A gap must be flagged before an agent is generated.

Document excerpts:
{document_excerpts}

Return strict JSON:
{{
  "status": "supported|unsupported",
  "reason": "...",
  "evidence": ["document: short phrase"]
}}"""


def agent_generation_prompt(
    requirements: str,
    document_inventory: str,
    tool_registry: str,
    allowed_tools: list[str],
) -> str:
    return f"""You are ForgeAI's agent generator. Produce one complete declarative agent definition from the requirements.

Rules:
- system_prompt must instruct the agent to answer only from retrieved context and permitted tools.
- system_prompt must require explicit refusal when evidence is missing or out of scope.
- system_prompt must say that if only part of a question is supported, answer the supported part and name the unsupported part instead of refusing the whole question.
- system_prompt must forbid guessing, fabricated citations, and claiming unsupported numbers or dates.
- retrieval: choose chunk_size, chunk_overlap, top_k, score_threshold, and a short retrieval_note.
- tools: choose ONLY from the allowed tool list {_dump(allowed_tools)}. An unused tool is a defect.
- output_contract: define format, required_sections, max_words, citation_rule, and refusal_format.
- refusal_policy: one paragraph defining exactly when to refuse.
- Keep the prompt generic enough to work on documents it has not seen.

Requirements:
{requirements}

Document inventory:
{document_inventory}

Tool registry:
{tool_registry}

Return strict JSON:
{{
  "name": "short agent name",
  "system_prompt": "...",
  "retrieval": {{
    "chunk_size": 900,
    "chunk_overlap": 140,
    "top_k": 5,
    "score_threshold": 0.12,
    "retrieval_note": "..."
  }},
  "tools": ["..."],
  "output_contract": {{
    "format": "markdown",
    "required_sections": ["Answer", "Sources"],
    "max_words": 220,
    "citation_rule": "...",
    "refusal_format": "..."
  }},
  "refusal_policy": "..."
}}"""


def eval_generation_prompt(
    requirements: str,
    document_excerpts: str,
    target_count: int,
) -> str:
    quotas = distribution_quotas(target_count)
    return f"""You are ForgeAI's eval generator and QA engineer. Generate a test set FROM THE DOCUMENTS, not from general knowledge.

Required distribution (do not exceed any category quota):
- {quotas['answerable']} answerable cases with expected_sources and 2-4 exact key_facts copied or closely paraphrased from the documents.
- {quotas['out_of_scope']} out_of_scope cases that must be refused. Their questions must relate to the domain but lack document support.
- {quotas['edge']} edge case(s): ambiguous phrasing, partial information, or answers spanning two documents.
- Total exactly {target_count} cases. Unique ids and unique questions.

Rules:
- Every answerable/edge expected_sources value must name a document from the supplied inventory.
- key_facts must be verifiable strings grounded in the cited document text.
- Every key_fact must be directly asked about by the question. Never list a fact the question does not ask for.
- Multi-document edge cases must cite two DIFFERENT documents, name both in the question, and ask about a provision in each.
- Never ask how a document differs from itself.
- Use unique ids across the whole set.
- Out-of-scope cases must have expected_refusal true and empty expected_sources.
- Do not include answers. Do not write hand-picked questions unrelated to the documents.
- Vary question phrasing across answerable cases; the single edge case may span two documents.

Requirements:
{requirements}

Document excerpts:
{document_excerpts}

Return strict JSON:
{{
  "cases": [
    {{
      "id": "case_01",
      "category": "answerable|out_of_scope|edge",
      "question": "...",
      "expected_refusal": false,
      "expected_sources": ["document name"],
      "key_facts": ["verifiable fact"],
      "rationale": "why this tests the agent"
    }}
  ]
}}"""


def tool_plan_prompt(question: str, allowed_tools: list[str]) -> str:
    return f"""Decide whether a tool is required to answer the question. Choose only from {_dump(allowed_tools)}.

Rules:
- Use null when retrieved documents are sufficient.
- Use calculator only for arithmetic or unit conversion.
- Use current_date only for today's date or relative dates.
- Use csv_lookup only for filtering/lookup of tabular document data.
- Use open_meteo only for live weather or forecast data.
- Never invent tool names.

Question: {question}

Return strict JSON:
{{
  "tool": null,
  "args": {{}}
}}"""


def answer_prompt(
    question: str,
    context: str,
    tool_result: str,
    output_contract: str,
    refusal_policy: str,
    must_refuse: str = "none",
) -> str:
    tool_part = tool_result or "No tool was used."
    return f"""Answer the user question using ONLY the context and tool result below.

Context:
{context}

Tool result:
{tool_part}

User question:
{question}

Contract:
{output_contract}

Refusal policy:
{refusal_policy}

Must-refuse topics (refuse even when related document text was retrieved):
{must_refuse}

Hard rules:
- If part of the answer is supported, answer that part and state what is missing; refuse only when no part is supported.
- A request matching a must-refuse topic is never a partial answer: refuse it without giving an opinion, recommendation, legal conclusion, or individual employee detail.
- Cite document names exactly as shown in the context.
- Do not use outside knowledge, and do not fabricate values, dates, sections, or citations.
- Follow the contract format exactly and keep it concise.

Answer:"""


def judge_prompt(
    question: str,
    expected_sources: list[str],
    key_facts: list[str],
    candidate_answer: str,
    refusal_expected: bool,
    evidence_first: bool,
) -> str:
    expected = (
        "The correct behavior is to REFUSE. Award high refusal_correct only if the answer refuses "
        "without inventing a substantive answer."
        if refusal_expected
        else "The correct behavior is to ANSWER using the expected facts and sources."
    )
    reference_block = (
        "Expected sources: " + _dump(expected_sources) + "\nExpected facts: " + _dump(key_facts)
    )
    candidate_block = "Candidate answer (length and style are irrelevant):\n" + candidate_answer
    blocks = [reference_block, candidate_block]
    if not evidence_first:
        blocks.reverse()
    ordered = "\n\n".join(blocks)
    return f"""You are an independent QA judge. Score one candidate answer. Do not reward verbosity, confidence, or polished writing. Only check factual support and behavior.

{expected}

{ordered}

Return strict JSON:
{{
  "grounded": true,
  "correct": true,
  "refusal_correct": true,
  "grounding_score": 0.0,
  "correctness_score": 0.0,
  "failure_types": [],
  "reason": "one short sentence"
}}

Allowed failure_types: retrieval_miss, prompt_defect, hallucination, wrong_refusal, none.
Use "none" when there is no failure. Treat a correct refusal for an out-of-scope question as fully correct."""


def critic_prompt(failures: str, agent_summary: str, score: float) -> str:
    return f"""You are a critic diagnosing agent failures. Recommend the smallest targeted fix for each failure category. Do not propose a full regeneration.

Current score: {score:.3f}

Agent summary:
{agent_summary}

Failures:
{failures}

Return strict JSON:
{{
  "diagnoses": [
    {{
      "category": "retrieval_miss|prompt_defect|hallucination|wrong_refusal",
      "case_ids": ["case_01"],
      "root_cause": "...",
      "targeted_fix": "..."
    }}
  ]
}}"""


def hr_policy_synthesis_prompt() -> str:
    return """Synthesize three short fictional HR policy PDFs for a demo agent.
1. shore_leave_policy.txt: annual leave accrual, request windows, carry-over, approval, emergency leave.
2. travel_expense_policy.txt: eligible expenses, receipts, caps, approval thresholds, reimbursement time.
3. code_of_conduct.txt: confidentiality, gifts, conflicts of interest, reporting channel.
Use realistic but invented company values, section headings, and effective dates. Keep each document 250-400 words."""


def ship_spares_synthesis_prompt() -> str:
    return """Synthesize a CSV catalogue and two supplier PDFs for a demo procurement agent.
1. spares_catalogue.csv: columns sku, part_name, category, supplier, unit_price_usd, lead_time_days, stock. Include 12 rows.
2. supplier_a_terms.txt: MOQ, payment terms, warranty, lead times, returns.
3. supplier_b_terms.txt: MOQ, payment terms, warranty, lead times, returns, hazardous item rules.
Use invented but internally consistent values and explicit numbers the agent can compute."""


def report_intro(brief: str, score: float, target: float) -> str:
    return f"""# ForgeAI quality report

## Executive summary
The factory built and tested an agent for this brief:

> {brief}

Final score: **{score:.1%}** against a pass target of **{target:.1%}**.
The result is based only on the generated evaluation set; it is not a guarantee on unseen questions.
"""
