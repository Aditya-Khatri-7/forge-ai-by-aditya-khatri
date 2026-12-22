from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did",
    "do", "does", "for", "from", "has", "have", "how", "i", "if", "in", "into", "is",
    "it", "its", "of", "on", "or", "our", "should", "that", "the", "their", "them",
    "then", "there", "these", "they", "this", "to", "was", "were", "what", "when",
    "where", "which", "who", "why", "will", "with", "would", "you", "your",
}

REFUSAL_MARKERS = (
    "not covered",
    "not in the",
    "not in our",
    "not in the provided",
    "not provided",
    "no information",
    "insufficient information",
    "cannot answer",
    "can't answer",
    "outside the scope",
    "outside my scope",
    "outside of scope",
    "i don't have",
    "i do not have",
    "unable to answer",
    "not specified",
    "not specify",
    "not stated",
    "not supported",
    "not covered by",
    "cannot verify",
    "no policy",
    "no document",
    "not available",
)


def json_loads(payload: str) -> Any:
    text = payload.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([index for index in (text.find("{"), text.find("[")) if index >= 0], default=-1)
        if start < 0:
            raise
        end_candidates = [text.rfind("}"), text.rfind("]")]
        end = max(end_candidates)
        if end <= start:
            raise
        return json.loads(text[start : end + 1])


def dump_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    return re.sub(r"\s+", " ", text).strip().lower()


def tokenize(text: str, remove_stopwords: bool = False) -> list[str]:
    words = re.findall(r"[a-z0-9]+", normalize(text))
    if remove_stopwords:
        words = [word for word in words if word not in STOPWORDS and len(word) > 2]
    return words


def stem_term(term: str) -> str:
    if len(term) <= 4:
        return term
    if term.endswith("ies"):
        return term[:-3] + "y"
    if term.endswith("s") and not term.endswith(("ss", "us")):
        return term[:-1]
    return term


def word_set(text: str) -> set[str]:
    return {stem_term(term) for term in tokenize(text, remove_stopwords=True)}


def fact_coverage(answer: str, key_facts: list[str]) -> float:
    answer_terms = word_set(answer)
    if not answer_terms:
        return 0.0
    scores: list[float] = []
    for fact in key_facts:
        fact_terms = word_set(fact)
        if not fact_terms:
            continue
        overlap = len(answer_terms & fact_terms) / len(fact_terms)
        scores.append(min(1.0, overlap))
    return sum(scores) / len(scores) if scores else 0.0


def refusal_detected(answer: str) -> bool:
    lowered = normalize(answer)
    if not any(marker in lowered for marker in REFUSAL_MARKERS):
        return False
    for part in re.split(r"(?<=[.!?])\s+|\n+", lowered):
        fragment = part.strip()
        if not fragment or fragment.startswith(
            ("sources:", "source:", "citations:", "citation:", "[")
        ):
            continue
        fragment = re.sub(r"^(?:answer|refusal)\s*:\s*", "", fragment).lstrip("- *").strip()
        if not fragment or any(marker in fragment for marker in REFUSAL_MARKERS):
            continue
        if len(tokenize(fragment, remove_stopwords=True)) >= 3:
            return False
    return True


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text or "") / 4))


def utc_now() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(value: str, max_length: int = 80) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    return (cleaned or "item")[:max_length].rstrip("._-")


def ensure_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def truncate(text: str, limit: int = 1200) -> str:
    text = text or ""
    return text if len(text) <= limit else text[:limit].rstrip() + "\n[truncated]"


def excerpt(text: str, limit: int = 600) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + "..."


def unique_strings(values: list[Any]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        key = normalize(text)
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return result


def parse_number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
