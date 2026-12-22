from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from . import prompts
from .document_loader import load_documents
from .generator import build_contract_text
from .models import AgentDefinition, Document
from .providers import ProviderBundle, ProviderError
from .retrieval import RetrievalIndex
from .tools import ToolExecutor
from .utils import normalize

SOURCE_PATTERN = re.compile(r"\[SOURCE:\s*([^\]|]+)\s*\|")


@dataclass
class AnswerResult:
    question: str
    answer: str
    sources: list[str]
    tools_used: list[str] = field(default_factory=list)
    tool_results: list[str] = field(default_factory=list)
    context: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "sources": self.sources,
            "tools_used": self.tools_used,
            "tool_results": self.tool_results,
            "context": self.context,
        }


class AgentRunner:
    def __init__(
        self,
        agent: AgentDefinition,
        documents: list[Document] | None = None,
        bundle: ProviderBundle | None = None,
        document_paths: list[str] | None = None,
    ) -> None:
        self.agent = agent
        self.documents = documents if documents is not None else []
        if not self.documents and document_paths:
            self.documents = load_documents(document_paths)
        self.bundle = bundle
        self.index = RetrievalIndex(
            self.documents,
            chunk_size=int(agent.retrieval.get("chunk_size", 900)),
            chunk_overlap=int(agent.retrieval.get("chunk_overlap", 140)),
        )
        self.tools = ToolExecutor(agent.tools, self.documents)

    @classmethod
    def from_definition(
        cls,
        definition_path: str,
        document_paths: list[str] | None = None,
        bundle: ProviderBundle | None = None,
    ) -> "AgentRunner":
        from .utils import load_json

        payload = load_json(definition_path)
        agent = AgentDefinition.from_dict(payload)
        return cls(agent=agent, document_paths=document_paths, bundle=bundle)

    def retrieve(self, question: str) -> str:
        results = self.index.search(
            question,
            top_k=int(self.agent.retrieval.get("top_k", 5)),
            score_threshold=float(self.agent.retrieval.get("score_threshold", 0.12)),
            doc_names=self.agent.source_documents or None,
        )
        return self.index.context(results)

    def plan_tool(self, question: str) -> tuple[str | None, dict[str, Any]]:
        if not self.agent.tools:
            return None, {}
        if self.bundle is None:
            return heuristic_tool_plan(question, self.agent.tools)
        try:
            payload = self.bundle.json_completion(
                prompts.tool_plan_prompt(question, self.agent.tools),
                temperature=0.0,
                max_tokens=600,
                label="tool planning",
            )
            tool = payload.get("tool")
            args = payload.get("args") if isinstance(payload.get("args"), dict) else {}
            if tool in self.agent.tools:
                return str(tool), args
            return None, {}
        except Exception:
            return heuristic_tool_plan(question, self.agent.tools)

    def answer(self, question: str) -> AnswerResult:
        if self.bundle is None:
            raise ProviderError("A provider bundle is required to run the generated agent.")
        context = self.retrieve(question)
        sources = unique_sources(SOURCE_PATTERN.findall(context))
        tool_name, tool_args = self.plan_tool(question)
        tool_results: list[str] = []
        tools_used: list[str] = []
        if tool_name:
            try:
                invocation = self.tools.execute(tool_name, tool_args)
                tool_results.append(f"{invocation.tool}: {invocation.result}")
                tools_used.append(invocation.tool)
            except Exception as exc:
                tool_results.append(f"{tool_name} failed: {exc}")
                tools_used.append(tool_name)
        prompt = prompts.answer_prompt(
            question=question,
            context=context,
            tool_result="\n".join(tool_results),
            output_contract=build_contract_text(self.agent),
            refusal_policy=self.agent.refusal_policy,
            must_refuse="; ".join(self.agent.must_refuse) or "none",
        )
        completion = self.bundle.text_completion(
            prompt=prompt,
            provider=self.bundle.primary,
            system=self.agent.system_prompt,
            temperature=0.1,
            max_tokens=1400,
        )
        answer = completion.text.strip()
        cited = unique_sources(SOURCE_PATTERN.findall(answer))
        if cited:
            sources = cited
        return AnswerResult(
            question=question,
            answer=answer,
            sources=sources,
            tools_used=tools_used,
            tool_results=tool_results,
            context=context,
        )


def unique_sources(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        name = value.strip()
        if name and normalize(name) not in seen:
            seen.add(normalize(name))
            result.append(name)
    return result


def heuristic_tool_plan(question: str, allowed_tools: list[str]) -> tuple[str | None, dict[str, Any]]:
    lowered = normalize(question)
    if "calculator" in allowed_tools and re.search(r"\d+\s*[+\-*/%]\s*\d+", question):
        expression = re.search(r"[\d\s().+\-*/%]+", question)
        return "calculator", {"expression": expression.group(0).strip() if expression else ""}
    if "current_date" in allowed_tools and any(
        term in lowered for term in ("today", "current date", "what date is it")
    ):
        return "current_date", {}
    if "open_meteo" in allowed_tools and any(
        term in lowered for term in ("weather", "temperature", "forecast")
    ):
        match = re.search(r"(?:in|for|at)\s+([A-Za-z][A-Za-z\s]{1,40})", question)
        return "open_meteo", {"location": (match.group(1).strip() if match else "London"), "days": 1}
    if "csv_lookup" in allowed_tools and any(
        term in lowered for term in ("sku", "stock", "supplier", "part", "catalogue", "catalog")
    ):
        match = re.search(r"\b([a-z_]+)\s*=\s*([a-zA-Z0-9._-]+)", question, re.IGNORECASE)
        if match:
            return "csv_lookup", {"filters": {match.group(1): match.group(2)}}
        return "csv_lookup", {"filters": {}}
    return None, {}
