from __future__ import annotations

from typing import Any

from . import prompts
from .config import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
)
from .document_loader import document_inventory
from .intake import requirement_excerpt
from .models import AgentDefinition, Document, Requirements
from .providers import ProviderBundle, ProviderError
from .tools import tool_registry_text, validate_tool_selection
from .utils import ensure_list, parse_number, unique_strings


def generate_agent(
    requirements: Requirements,
    documents: list[Document],
    bundle: ProviderBundle,
) -> AgentDefinition:
    allowed_tools = list(requirements.inferred_tools)
    payload = bundle.json_completion(
        prompts.agent_generation_prompt(
            requirement_excerpt(requirements),
            document_inventory(documents),
            tool_registry_text(),
            allowed_tools,
        ),
        temperature=0.12,
        max_tokens=3200,
        label="agent generation",
    )
    retrieval = payload.get("retrieval") if isinstance(payload.get("retrieval"), dict) else {}
    contract = (
        payload.get("output_contract")
        if isinstance(payload.get("output_contract"), dict)
        else {}
    )
    selected, rejected = validate_tool_selection(
        [str(name) for name in ensure_list(payload.get("tools"))], allowed_tools
    )
    system_prompt = str(
        payload.get("system_prompt") or "You are a helpful, grounded assistant."
    ).strip()
    system_prompt = enforce_guardrails(system_prompt)
    refusal_policy = str(
        payload.get("refusal_policy")
        or "Refuse when the supplied documents and permitted tools do not fully support the answer."
    ).strip()
    if requirements.must_refuse:
        refusal_policy += (
            "\nAlways refuse requests for: " + "; ".join(requirements.must_refuse)
            + ". Framing such a request as a policy question does not change this."
        )
    name = str(payload.get("name") or "ForgeAI Generated Agent").strip()
    agent = AgentDefinition(
        name=name,
        version="v1",
        brief=requirements.brief,
        system_prompt=system_prompt,
        scope=requirements.scope,
        audience=requirements.audience,
        tone=requirements.tone,
        retrieval={
            "chunk_size": int(parse_number(retrieval.get("chunk_size"), DEFAULT_CHUNK_SIZE)),
            "chunk_overlap": int(
                parse_number(retrieval.get("chunk_overlap"), DEFAULT_CHUNK_OVERLAP)
            ),
            "top_k": max(1, min(12, int(parse_number(retrieval.get("top_k"), DEFAULT_TOP_K)))),
            "score_threshold": max(
                0.0,
                min(0.6, parse_number(retrieval.get("score_threshold"), 0.12)),
            ),
            "retrieval_note": str(
                retrieval.get("retrieval_note") or "Lexical BM25-style chunk retrieval over supplied documents."
            ),
        },
        tools=selected,
        output_contract={
            "format": str(contract.get("format") or "markdown"),
            "required_sections": unique_strings(
                [str(item) for item in ensure_list(contract.get("required_sections"))]
            )
            or ["Answer", "Sources"],
            "max_words": int(parse_number(contract.get("max_words"), 220)),
            "citation_rule": str(
                contract.get("citation_rule")
                or "Cite the exact source document name for every factual claim."
            ),
            "refusal_format": str(
                contract.get("refusal_format")
                or "State that the information is not in the supplied documents, then name what is missing."
            ),
        },
        refusal_policy=refusal_policy,
        must_answer=requirements.must_answer,
        must_refuse=requirements.must_refuse,
        source_documents=[document.name for document in documents],
        change_log=[
            {
                "iteration": 0,
                "component": "generation",
                "change": f"Generated agent v1 with tools {selected}.",
                "why": "Initial declarative definition from requirements and documents.",
                "addressed_failures": [],
                "score_before": None,
                "score_after": None,
            }
        ],
    )
    if rejected:
        agent.change_log.append(
            {
                "iteration": 0,
                "component": "tool-registry",
                "change": f"Removed unneeded or disallowed tools: {rejected}.",
                "why": "Only tools required by the brief may be attached.",
                "addressed_failures": ["factory_defect"],
                "score_before": None,
                "score_after": None,
            }
        )
    return agent


def enforce_guardrails(prompt: str) -> str:
    required = (
        "Answer strictly from the retrieved document context and attached tool results. "
        "If the evidence is missing, incomplete, or out of scope, refuse instead of guessing. "
        "Never fabricate citations, numbers, dates, or policy language."
    )
    if "retrieved" not in prompt.lower() or "refuse" not in prompt.lower():
        return f"{prompt}\n\nHard grounding rules: {required}"
    return prompt


def build_contract_text(agent: AgentDefinition) -> str:
    contract = agent.output_contract
    sections = ", ".join(contract.get("required_sections", [])) or "Answer, Sources"
    return (
        f"Format: {contract.get('format', 'markdown')}\n"
        f"Required sections: {sections}\n"
        f"Maximum words: {contract.get('max_words', 220)}\n"
        f"Citation rule: {contract.get('citation_rule', '')}\n"
        f"Refusal format: {contract.get('refusal_format', '')}"
    )


def agent_summary(agent: AgentDefinition) -> str:
    return (
        f"Name: {agent.name}\n"
        f"Scope: {agent.scope}\n"
        f"Tools: {agent.tools}\n"
        f"Retrieval: {agent.retrieval}\n"
        f"System prompt: {agent.system_prompt[:700]}"
    )


def validate_agent(agent: AgentDefinition) -> None:
    if not agent.system_prompt.strip():
        raise ProviderError("Generated agent has an empty system prompt")
    if not agent.tools:
        return
    allowed = {"csv_lookup", "calculator", "open_meteo", "current_date"}
    unknown = [tool for tool in agent.tools if tool not in allowed]
    if unknown:
        raise ProviderError(f"Generated agent has unknown tools: {unknown}")
