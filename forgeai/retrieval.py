from __future__ import annotations

from collections import Counter
from math import log1p
from typing import Iterable

from .document_loader import chunk_documents
from .models import Chunk, Document, RetrievedChunk
from .utils import normalize, stem_term, tokenize


class RetrievalIndex:
    def __init__(
        self,
        documents: list[Document],
        chunk_size: int = 900,
        chunk_overlap: int = 140,
    ) -> None:
        self.documents = documents
        self.chunks = chunk_documents(documents, chunk_size, chunk_overlap)
        self.doc_freq: Counter[str] = Counter()
        for chunk in self.chunks:
            self.doc_freq.update(
                {stem_term(term) for term in tokenize(chunk.text, remove_stopwords=True)}
            )
        self.total = max(1, len(self.chunks))

    def _idf(self, term: str) -> float:
        return log1p(self.total / (1 + self.doc_freq[term]))

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.12,
        doc_names: Iterable[str] | None = None,
    ) -> list[RetrievedChunk]:
        allowed = set(doc_names) if doc_names is not None else None
        query_terms = [stem_term(term) for term in tokenize(query, remove_stopwords=True)]
        if not query_terms:
            return []
        query_weights = {term: self._idf(term) for term in set(query_terms)}
        max_weight = sum(query_weights.values()) or 1.0
        normalized_query = normalize(query)
        query_doc_terms = {stem_term(term) for term in tokenize(query, remove_stopwords=True)}
        results: list[RetrievedChunk] = []
        for chunk in self.chunks:
            if allowed is not None and chunk.doc_name not in allowed:
                continue
            chunk_terms = {
                stem_term(term) for term in tokenize(chunk.text, remove_stopwords=True)
            }
            matched = [term for term in query_weights if term in chunk_terms]
            if not matched:
                continue
            score = sum(query_weights[term] for term in matched) / max_weight
            if normalized_query and normalized_query in normalize(chunk.text):
                score += 0.2
            name_terms = set(tokenize(chunk.doc_name, remove_stopwords=True)) - {"pdf", "csv", "txt", "md"}
            if name_terms and name_terms <= query_doc_terms:
                score += 0.25
            rare_bonus = min(0.1, 0.02 * len(matched))
            score = min(1.0, score + rare_bonus)
            if score >= score_threshold:
                results.append(RetrievedChunk(chunk=chunk, score=round(score, 4)))
        results.sort(key=lambda item: (-item.score, item.chunk.chunk_id))
        return results[:top_k]

    def context(self, results: list[RetrievedChunk], max_chars: int = 900) -> str:
        blocks = []
        for item in results:
            body = item.chunk.text
            if len(body) > max_chars:
                body = body[:max_chars].rstrip() + "..."
            blocks.append(
                f"[SOURCE: {item.chunk.doc_name} | chunk {item.chunk.chunk_id} | score {item.score:.2f}]\n{body}"
            )
        return "\n\n".join(blocks) or "No relevant context found."
